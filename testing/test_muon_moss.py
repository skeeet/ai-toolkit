"""Tiny real MOSS adapter/update/resume integration; no pretrained weights."""

from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.machinery
import importlib.util
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from testing.test_muon_training import process
from toolkit.optimizer import get_optimizer

ROOT = Path(__file__).resolve().parents[1]


class MuonMossTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # The production registry eagerly imports unrelated GPU extensions.
        # Give normal Python imports only the package path under test instead.
        name = "extensions_built_in.diffusion_models"
        package = types.ModuleType(name)
        package.__package__ = name
        package.__path__ = [str(ROOT / "extensions_built_in/diffusion_models")]
        package.__spec__ = importlib.machinery.ModuleSpec(
            name, loader=None, is_package=True
        )
        package.__spec__.submodule_search_locations = package.__path__
        previous_package = sys.modules.get(name)
        sys.modules[name] = package
        try:
            cls.transformers = importlib.import_module(
                name + ".moss_image.src.transformer"
            )
            cls.MossImageModel = importlib.import_module(
                name + ".moss_image.moss_image"
            ).MossImageModel
        finally:
            if previous_package is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous_package
        from toolkit.config_modules import ModelConfig, NetworkConfig
        from toolkit.lora_special import LoRASpecialNetwork

        cls.ModelConfig, cls.NetworkConfig = ModelConfig, NetworkConfig
        cls.LoRASpecialNetwork = LoRASpecialNetwork
        cls.grouping = None
        if importlib.util.find_spec("toolkit.optimizer_param_groups"):
            cls.grouping = staticmethod(
                importlib.import_module(
                    "toolkit.optimizer_param_groups"
                ).group_network_params_by_transformer_block
            )
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def base(self) -> torch.nn.Module:
        return self.transformers.MossImageTransformer(
            self.transformers.MossImageParams(
                dim=16,
                ffn_dim=32,
                num_heads=2,
                num_layers=2,
                text_dim=16,
                freq_dim=16,
                latent_channels=4,
            )
        )

    def build(
        self,
        base_state: dict[str, torch.Tensor],
        adapter: str,
        full_rank: bool,
        split: bool,
        grouped: bool,
    ) -> tuple[
        torch.nn.Module, Any, torch.nn.Module, torch.optim.Optimizer, SimpleNamespace
    ]:
        cls = (
            self.transformers.MossImageSplitQKVTransformer
            if split
            else self.transformers.MossImageTransformer
        )
        model = cls.load_from_state_dict(copy.deepcopy(base_state), torch.float32)
        owner = self.MossImageModel(
            "cpu",
            self.ModelConfig(
                name_or_path="MOSS-Image-Base",
                arch="moss_image",
                model_kwargs={"split_qkv": split},
            ),
            dtype="float32",
        )
        model.requires_grad_(False)
        rank = 2 if adapter == "lora" else 1
        config = self.NetworkConfig(
            type=adapter,
            linear=rank,
            linear_alpha=rank,
            lokr_factor=4,
            lokr_full_rank=full_rank,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            network = self.LoRASpecialNetwork(
                text_encoder=None,
                unet=model,
                lora_dim=config.linear,
                alpha=config.linear_alpha,
                network_config=config,
                network_type=adapter,
                is_transformer=True,
                transformer_only=True,
                train_text_encoder=False,
                base_model=owner,
                target_lin_modules=owner.target_lora_modules,
            )
            network.apply_to(None, model, False, True)
        network._update_torch_multiplier()
        network.train()
        model.train()
        model.enable_gradient_checkpointing()
        network.enable_gradient_checkpointing()
        groups = network.prepare_optimizer_params(None, 0.002, None)
        if grouped:
            groups = self.grouping(
                groups, model, network.unet_loras, owner.get_transformer_block_names()
            )
            # Check real block ownership, independent of the grouping helper.
            expected = []
            for block in model.layers:
                children = {id(child) for child in block.modules()}
                expected.append(
                    {
                        id(p)
                        for module in network.unet_loras
                        if id(module.org_module[0]) in children
                        for p in module.parameters()
                    }
                )
            self.assertEqual(len(groups), 2)
            self.assertEqual(
                [{id(p) for p in group["params"]} for group in groups], expected
            )
            for index, group in enumerate(groups):
                group["lr"] = 0.002 * (index + 1)
        parameter_ids = [id(p) for group in groups for p in group["params"]]
        self.assertEqual(len(parameter_ids), len(set(parameter_ids)))
        self.assertEqual(set(parameter_ids), {id(p) for p in network.parameters()})
        self.assertTrue(all(p.ndim == 2 for group in groups for p in group["params"]))
        optimizer = get_optimizer(groups, "muon", 0.002)
        trainer, _ = process()
        trainer.optimizer, trainer.params = optimizer, groups

        def backward(
            data: dict[str, torch.Tensor], accum_scale: float = 1
        ) -> torch.Tensor:
            with network:
                loss = model(**data).float().square().mean()
                (loss * accum_scale).backward()
            return loss.detach()

        trainer.train_single_accumulation = backward
        return model, owner, network, optimizer, trainer

    def test_real_adapter_matrix_updates_grouping_checkpoint_resume_and_accumulation(
        self,
    ) -> None:
        layouts = (
            [False, True]
            if hasattr(self.transformers, "MossImageSplitQKVTransformer")
            else [False]
        )
        grouping_modes = [False, True] if self.grouping is not None else [False]
        for adapter, full_rank in (("lora", False), ("lokr", True), ("lokr", False)):
            for split in layouts:
                for grouped in grouping_modes:
                    with self.subTest(
                        adapter=adapter,
                        full_rank=full_rank,
                        split=split,
                        grouped=grouped,
                    ):
                        torch.manual_seed(412)
                        base_state = copy.deepcopy(self.base().state_dict())
                        model, owner, network, optimizer, trainer = self.build(
                            base_state, adapter, full_rank, split, grouped
                        )
                        frozen = {
                            name: value.detach().clone()
                            for name, value in model.named_parameters()
                        }
                        before = {
                            name: value.detach().clone()
                            for name, value in network.named_parameters()
                        }
                        data = dict(
                            hidden_states=torch.randn(1, 4, 2, 2),
                            timestep=torch.tensor([500.0]),
                            encoder_hidden_states=torch.randn(1, 3, 16),
                        )
                        with torch.no_grad(), network:
                            initial_output = model(**data).clone()
                        for _ in range(2):
                            trainer.hook_train_loop([data])
                        with torch.no_grad(), network:
                            self.assertFalse(torch.equal(model(**data), initial_output))
                        self.assertTrue(
                            any(
                                not torch.equal(p, before[name])
                                for name, p in network.named_parameters()
                            )
                        )
                        for index in range(2):
                            names = ("q", "k", "v") if split else ("qkv",)
                            for projection in names:
                                modules = [
                                    module
                                    for module in network.unet_loras
                                    if module.org_module[0]
                                    is model.layers[index].proj[projection]
                                ]
                                self.assertEqual(len(modules), 1)
                                if adapter == "lokr":
                                    self.assertEqual(modules[0].use_w2, full_rank)
                                    self.assertEqual(
                                        hasattr(modules[0], "lokr_w2_a"), not full_rank
                                    )
                                matches = [
                                    p
                                    for module in network.unet_loras
                                    if module.org_module[0]
                                    is model.layers[index].proj[projection]
                                    for p in module.parameters()
                                ]
                                self.assertTrue(matches)
                                self.assertTrue(
                                    any(
                                        optimizer.state[p]["momentum_buffer"]
                                        .abs()
                                        .sum()
                                        > 0
                                        for p in matches
                                    )
                                )
                        for name, parameter in model.named_parameters():
                            self.assertIsNone(parameter.grad)
                            torch.testing.assert_close(
                                parameter, frozen[name], rtol=0, atol=0
                            )
                        with tempfile.TemporaryDirectory(
                            prefix="muon-moss-"
                        ) as directory:
                            checkpoint = str(Path(directory) / "adapter.safetensors")
                            network.save_weights(checkpoint, dtype=torch.float32)
                            saved_optimizer = copy.deepcopy(optimizer.state_dict())
                            (
                                other_model,
                                other_owner,
                                other_net,
                                other_opt,
                                other_trainer,
                            ) = self.build(
                                base_state, adapter, full_rank, split, grouped
                            )
                            with contextlib.redirect_stdout(io.StringIO()):
                                other_net.load_weights(checkpoint)
                            other_opt.load_state_dict(saved_optimizer)
                            for (name, parameter), (other_name, other_parameter) in zip(
                                network.named_parameters(), other_net.named_parameters()
                            ):
                                self.assertEqual(name, other_name)
                                torch.testing.assert_close(
                                    parameter, other_parameter, rtol=0, atol=0
                                )
                            # Compare real repeated-call accumulation with one
                            # combined optimizer update after checkpoint resume.
                            trainer.train_config.gradient_accumulation_steps = 2
                            trainer.is_grad_accumulation_step = True
                            trainer.hook_train_loop(data)
                            trainer.is_grad_accumulation_step = False
                            trainer.hook_train_loop(data)
                            other_trainer.hook_train_loop([data, data])
                            for parameter, other_parameter in zip(
                                network.parameters(), other_net.parameters()
                            ):
                                torch.testing.assert_close(
                                    parameter, other_parameter, rtol=0, atol=0
                                )
                                torch.testing.assert_close(
                                    optimizer.state[parameter]["momentum_buffer"],
                                    other_opt.state[other_parameter]["momentum_buffer"],
                                    rtol=0,
                                    atol=0,
                                )


if __name__ == "__main__":
    unittest.main()
