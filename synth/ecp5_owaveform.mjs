// Audit babytalk's Stage 1 and parrot RTL modules through @owaveform/synth's
// native Lattice ECP5 technology mapper (LUT4, DFF, MULT18X18D, DP16KD).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate } from '../../owaveform/packages/kernel/src/index.ts';
import { synthesize, optimize, techmap } from '../../owaveform/packages/synth/src/index.ts';

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.join(here, 'out');

const targets = [
  { file: 'parrot_pre.v', top: 'parrot_pre' },
  { file: 'parrot_post.v', top: 'parrot_post' },
  { file: 'talk_head.v', top: 'mlp_seq' },
  { file: 'talk_lm.v', top: 'talk_lm' },
];

const results = {};
for (const { file, top } of targets) {
  const src = fs.readFileSync(path.join(out, file), 'utf8');
  try {
    const nl = optimize(synthesize(elaborate(parse(src), top)));
    const mapped = techmap(nl);
    results[top] = {
      status: 'ok',
      lut4: mapped.luts.length,
      dff: mapped.ffs.length,
      mult18x18d: mapped.muls.length,
      dp16kd: mapped.brams.length,
    };
  } catch (err) {
    results[top] = {
      status: 'outside_sync_bram_subset',
      reason: err instanceof Error ? err.message : String(err),
    };
  }
}

console.log(JSON.stringify(results));
