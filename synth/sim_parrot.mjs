// Simulate both parrot chips in owaveform on the short stream and
// require every printed number -- learning-curve points and final
// counts -- to equal the integer reference, then dump the learner's
// change lists for the figure.
//
//   cd ../owaveform/tools/bench && node_modules/.bin/tsx ../../../babytalk/synth/sim_parrot.mjs
//
// Expects an owaveform checkout beside this repository.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../owaveform/packages/kernel/src/index.ts';

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.join(here, 'out');
const ref = JSON.parse(fs.readFileSync(path.join(out, 'parrot_ref.json'), 'utf8'));

const frames = ref.learn_short + ref.eval_short;
const maxTime = ref.frame * frames * 10 + 200;

for (const kind of ['post', 'pre']) {
  const design = fs.readFileSync(path.join(out, `parrot_${kind}.v`), 'utf8');
  const tb = fs.readFileSync(path.join(out, `parrot_${kind}_otb.v`), 'utf8');
  const sim = simulate(elaborate(parse(design + '\n' + tb)), { maxTime });
  if (sim.warnings.length) console.warn('warnings:', sim.warnings);

  const want = ref[`${kind}_short`];
  const steps = sim.output
    .filter((l) => /^STEP /.test(l))
    .map((l) => l.split(' ').slice(1).map(Number));
  if (JSON.stringify(steps) !== JSON.stringify(want.steps))
    throw new Error(`${kind}: STEP lines differ from the reference`);
  const result = sim.output.find((l) => /^RESULT /.test(l));
  if (result !== `RESULT OK hits=${want.hits} ehits=${want.ehits}`)
    throw new Error(`${kind}: ${result} (want hits=${want.hits} ehits=${want.ehits})`);
  console.log(
    `owaveform parrot_${kind}: ${steps.length} learning-curve points and ` +
      `the final counts match the reference bit for bit ` +
      `(held-out ${want.ehits}/${ref.eval_short})`,
  );

  if (kind === 'pre') {
    const keep = ['clk', 'rst', 'pred', 'ph', 'cur', 'best', 'bestj'];
    const trace = Object.fromEntries(keep.map((k) => [k, sim.changes.get(k) ?? []]));
    fs.writeFileSync(
      path.join(out, 'parrot_trace.json'),
      JSON.stringify({ endTime: sim.endTime, changes: trace }),
    );
    console.log(`wrote ${path.join(out, 'parrot_trace.json')}`);
  }
}
