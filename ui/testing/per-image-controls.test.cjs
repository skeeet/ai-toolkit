const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');
const ts = require('typescript');

// Keep this loader self-contained so the adaptive patch can be installed and
// tested without the independently packaged Muon patch.
const widgets = { NumberInput() {}, SelectInput() {} };
const filename = path.resolve(__dirname, '../src/app/jobs/new/PerImageAdaptiveControls.tsx');
const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
}).outputText;
const compiled = { exports: {} };
const resolve = name => name === '@/components/formInputs' ? widgets : require(name);
vm.runInThisContext(`(function(require,module,exports){${code}\n})`, { filename })(resolve, compiled, compiled.exports);
const Controls = compiled.exports.default;
function elements(tree) {
  if (Array.isArray(tree)) return tree.flatMap(elements);
  if (!tree || !tree.props) return [];
  return [tree, ...elements(tree.props.children)];
}
function job(settings, overrides = {}) {
  return { config: { process: [{
    model: { arch: 'moss_image' }, network: { type: 'lora' },
    train: { per_image_adaptive: settings }, ...overrides,
  }] } };
}
function render(jobConfig) {
  const calls = [];
  const before = JSON.stringify(jobConfig);
  const tree = Controls({ jobConfig, setJobConfig: (...args) => calls.push(args) });
  assert.equal(JSON.stringify(jobConfig), before, 'rendering must not rewrite a loaded config');
  assert.deepEqual(calls, [], 'rendering must not emit updates');
  return { tree, controls: elements(tree), calls };
}
function selector(rendered) {
  return rendered.controls.find(e => e.type === widgets.SelectInput);
}

test('old jobs default to Off without inserting a config object', () => {
  const rendered = render(job(undefined));
  const input = selector(rendered);
  assert.equal(input.props.value, 'off');
  assert.deepEqual(input.props.options.map(o => o.value), ['off', 'observe', 'adaptive']);
  assert.equal(rendered.controls.some(e => e.type === widgets.NumberInput), false);
  input.props.onChange('off');
  assert.deepEqual(rendered.calls, [[undefined, 'config.process[0].train.per_image_adaptive']]);
});

test('enabling Observe or Adaptive sets mode without inventing advanced settings', () => {
  for (const mode of ['observe', 'adaptive']) {
    const rendered = render(job(undefined));
    selector(rendered).props.onChange(mode);
    assert.deepEqual(rendered.calls, [[{ mode }, 'config.process[0].train.per_image_adaptive']]);
    const active = render(job({ mode }));
    assert.equal(selector(active).props.value, mode);
    assert.equal(active.controls.find(e => e.type === widgets.NumberInput).props.value, 2);
  }
});

test('all mode transitions retain user-defined YAML settings without mutating their source', () => {
  for (const from of ['off', 'observe', 'adaptive']) {
    for (const to of ['off', 'observe', 'adaptive']) {
      const settings = { mode: from, warmup_epochs: 6, throttle_mult: 0.4, easy_mult: 1.07, window: 7 };
      const rendered = render(job(settings));
      selector(rendered).props.onChange(to);
      assert.deepEqual(rendered.calls, [[{ ...settings, mode: to }, 'config.process[0].train.per_image_adaptive']]);
      assert.equal(settings.mode, from);
    }
  }
});

test('warmup control preserves loaded value and writes its exact nested config key', () => {
  const settings = { mode: 'observe', warmup_epochs: 5, easy_mult: 1.05 };
  const rendered = render(job(settings));
  const input = rendered.controls.find(e => e.type === widgets.NumberInput);
  assert.equal(input.props.value, 5);
  assert.equal(input.props.min, 2);
  input.props.onChange(7);
  assert.deepEqual(rendered.calls, [[7, 'config.process[0].train.per_image_adaptive.warmup_epochs']]);
  assert.deepEqual(settings, { mode: 'observe', warmup_epochs: 5, easy_mult: 1.05 });
});

test('eligible adapter jobs expose controls; unsupported old jobs hide them', () => {
  assert.notEqual(render(job(undefined)).tree, null);
  assert.notEqual(render(job(undefined, { network: { type: 'lokr' } })).tree, null);
  for (const overrides of [
    { model: { arch: 'qwen_image_edit' } }, { network: undefined }, { network: { type: 'other' } },
  ]) {
    assert.equal(render(job(undefined, overrides)).tree, null);
  }
});

test('unsupported saved settings stay visible and can be disabled without losing custom options', () => {
  for (const mode of ['observe', 'adaptive']) {
    const settings = { mode, warmup_epochs: 3, stuck_floor: 0.3 };
    const rendered = render(job(settings, { network: undefined }));
    const input = selector(rendered);
    assert.notEqual(rendered.tree, null);
    assert.equal(input.props.value, mode);
    assert.deepEqual(input.props.options.map(o => o.value), ['off', mode]);
    input.props.onChange('off');
    assert.deepEqual(rendered.calls, [[{ ...settings, mode: 'off' }, 'config.process[0].train.per_image_adaptive']]);
  }
});
