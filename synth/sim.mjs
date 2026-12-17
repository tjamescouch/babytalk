// Simulate the generated prediction head in owaveform (the same kernel
// that will sit behind the board work), check every sample against the
// reference, and dump the change lists for render.py's waveform figure.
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

const sim = simulate(elaborate(parse(design + '\n' + tb)), { maxTime: 80000 });
if (sim.warnings.length) console.warn('warnings:', sim.warnings);

const lines = sim.output.filter((l) => /^SAMPLE /.test(l));
if (lines.length !== ref.argmax.length)
  throw new Error(`expected ${ref.argmax.length} samples, got ${lines.length}`);

for (let i = 0; i < lines.length; i++) {
  const m = lines[i].match(/^SAMPLE (\d+): pred=(\d+)/);
  if (!m || Number(m[1]) !== i) throw new Error(`bad line: ${lines[i]}`);
  const pred = Number(m[2]);
  if (pred !== ref.argmax[i])
    throw new Error(
      `sample ${i}: owaveform pred=${pred}, model says ${ref.argmax[i]}`,
    );
}
console.log(
  `owaveform: all ${lines.length} probes agree with the model -- the ` +
    `simulated chip picks the float model's next character every time`,
);

// change lists for the waveform figure
const keep = ['clk', 'rst', 'start', 'done', 'pred', 'y39', 'y46', 'y57', 'y59'];
const trace = Object.fromEntries(keep.map((k) => [k, sim.changes.get(k) ?? []]));
fs.writeFileSync(
  path.join(out, 'trace.json'),
  JSON.stringify({ endTime: sim.endTime, changes: trace }),
);
console.log(`wrote ${path.join(out, 'trace.json')}`);
