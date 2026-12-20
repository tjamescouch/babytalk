// Simulate the compiled prediction head in owaveform (the same kernel
// that will sit behind the board work): its testbench demands sel2rtl's
// integer logits bit for bit, and every pick must be the model's next
// character. Dumps the change lists for render.py's waveform figure.
//
//   cd ../owaveform/tools/bench && node_modules/.bin/tsx ../../../babytalk/synth/sim.mjs
//
// Expects an owaveform checkout beside this repository.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../owaveform/packages/kernel/src/index.ts';

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.join(here, 'out');
const design = fs.readFileSync(path.join(out, 'talk_head.v'), 'utf8');
const tb = fs.readFileSync(path.join(out, 'talk_head_tb.v'), 'utf8');
const ref = JSON.parse(fs.readFileSync(path.join(out, 'talk_ref.json'), 'utf8'));
const ints = JSON.parse(fs.readFileSync(path.join(out, 'talk_head_ints.json'), 'utf8'));
const head = JSON.parse(fs.readFileSync(path.join(here, 'head.json'), 'utf8'));
const W = head.format.width;
const PICK = 'o_y__65'; // after the 65 logits

const sim = simulate(elaborate(parse(design + '\n' + tb)), { maxTime: 80000 });
if (sim.warnings.length) console.warn('warnings:', sim.warnings);
const ok = sim.output.find((l) => /^RTL OK: \d+ steps bit-exact/.test(l));
if (!ok) throw new Error(`owaveform: no RTL OK\n${sim.output.slice(0, 8).join('\n')}`);

// the testbench's step counter t ticks once per checked answer
const signed = (v) => (Number(v) >= 2 ** (W - 1) ? Number(v) - 2 ** W : Number(v));
const at = (name, time) => {
  let v = 0;
  for (const [t, x] of sim.changes.get(name) ?? []) if (t <= time) v = signed(x);
  return v;
};
const checks = (sim.changes.get('t') ?? []).filter(([, v]) => Number(v) >= 1);
if (checks.length !== ref.argmax.length)
  throw new Error(`expected ${ref.argmax.length} answers, saw ${checks.length}`);
checks.forEach(([time], i) => {
  const pred = at(PICK, time) >> ints.frac;
  if (pred !== ref.argmax[i] || pred !== ints.pred[i])
    throw new Error(`probe ${i}: owaveform pick=${pred}, model says ${ref.argmax[i]}`);
});
console.log(
  `owaveform: ${ok}; all ${checks.length} picks are the float model's ` +
    `next character`,
);

// change lists for the waveform figure, as signed numbers, the pick as a
// character index
const lane = (name, shift = 0) =>
  (sim.changes.get(name) ?? []).map(([t, v]) => [t, signed(v) >> shift, 0]);
const trace = {
  clk: lane('clk'),
  rst: lane('rst'),
  check: checks.map(([t, v]) => [t, Number(v), 0]),
  pred: lane(PICK, ints.frac),
  y57: lane('o_y__57'),
  y59: lane('o_y__59'),
};
fs.writeFileSync(
  path.join(out, 'trace.json'),
  JSON.stringify({ endTime: sim.endTime, changes: trace }),
);
console.log(`wrote ${path.join(out, 'trace.json')}`);
