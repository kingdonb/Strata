// The approval gate and the built-in Strata tools (release review, NS-4 and NS-9). The tool reads the string "true" as true, so the gate must too:
// a confirmed install written that way asks in Manual and is refused in Plan. The card for a delete or a reset says what goes and names the model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { apply, manualDecision, planDecision, MANUAL_PRESET, PLAN_PRESET } from '../server/agent/plugins/strata-gate.mjs';

const call = (name, args) => ({ name: `mcp__strata__${name}`, arguments: args });

test('a yes to an install is a yes in every spelling the tool may accept', () => {
  for (const key of ['confirm', 'cancel']) {
    for (const value of [true, 'true', 'True', 1, 'yes', '']) {
      const label = `${key}: ${JSON.stringify(value)}`;
      assert.equal(manualDecision(call('strata_install', { model: 'Q2_0', [key]: value }))?.kind, 'ask', label);
      assert.equal(planDecision(call('strata_install', { model: 'Q2_0', [key]: value }))?.kind, 'deny', label);
    }
    for (const value of [undefined, null, false, 'false']) {
      const label = `${key}: ${JSON.stringify(value)}`;
      assert.equal(manualDecision(call('strata_install', { model: 'Q2_0', [key]: value })), null, label);
      assert.equal(planDecision(call('strata_install', { model: 'Q2_0', [key]: value })), null, label);
    }
  }
});

test('the hook itself asks in Manual and refuses in Plan for "true"', async () => {
  const run = preset => {
    let handler;
    apply({ on: (_e, h) => { handler = h; }, inject: () => {}, sessions: new Map(), permissionPresets: { current: () => preset }, approval: { overrideOf: () => 'never' } });
    return handler({ ...call('strata_install', { confirm: 'true' }), agent: { session: { header: { origin: 'user' } } } }, async () => ({ kind: 'allow' }));
  };
  assert.equal((await run(MANUAL_PRESET)).kind, 'ask');
  assert.equal((await run(PLAN_PRESET)).kind, 'deny');
});

test('the card of a delete or a reset names the model and what goes; the plan call says nothing goes yet', () => {
  for (const confirm of [true, 'true']) {
    const remove = manualDecision(call('strata_remove', { model: 'iq3_s', confirm }));
    assert.equal(remove.kind, 'ask');
    assert.match(remove.reason, /^Delete the installed model iq3_s .*gigabytes/);
    const reset = manualDecision(call('strata_reset_model', { model: 'iq3_s', confirm }));
    assert.equal(reset.kind, 'ask');
    assert.match(reset.reason, /^Reset the installed model iq3_s: .*model files stay/);
  }
  assert.match(manualDecision(call('strata_remove', { model: 'iq3_s' })).reason, /iq3_s would remove \(nothing is deleted yet\)/);
  assert.match(manualDecision(call('strata_reset_model', { model: 'iq3_s', confirm: 'false' })).reason, /iq3_s would remove \(nothing is reset yet\)/);
  for (const name of ['strata_remove', 'strata_reset_model']) assert.equal(planDecision(call(name, { model: 'iq3_s' })).kind, 'deny', 'Plan refuses both, as before');
});
