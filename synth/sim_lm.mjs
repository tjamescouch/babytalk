// Stage 3 verification in owaveform: simulate the full 34k-weight Q5.11
// autoregressive transformer storyteller (talk_lm.v + talk_lm_tb.v), verify
// byte-for-byte agreement with qref.py and Icarus over all 40 generated
// characters, and dump real change lists for render_lm.py's waveform figure.
//
//   cd ../owaveform/tools/bench && node_modules/.bin/tsx ../../../babytalk/synth/sim_lm.mjs
//
// Optional flags (used by distill_taught.py to verify distilled weights on the
// same unmodified talk_lm.v RTL):
//   --w-hex <file>   --tb <file>   --gen-ref <file>   --trace-out <file|none>
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, Kernel } from '../../owaveform/packages/kernel/src/index.ts';

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.join(here, 'out');

function argVal(flag, fallback) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 && idx + 1 < process.argv.length ? process.argv[idx + 1] : fallback;
}

const wHexPath = path.resolve(out, argVal('--w-hex', 'talk_lm_w.hex'));
const tbPath = path.resolve(out, argVal('--tb', 'talk_lm_tb.v'));
const genRefPath = path.resolve(out, argVal('--gen-ref', 'talk_gen_ref.json'));
const traceOutArg = argVal('--trace-out', 'lm_trace.json');

const designSrc = fs.readFileSync(path.join(out, 'talk_lm.v'), 'utf8');
const tbSrc = fs.readFileSync(tbPath, 'utf8');
const talkRef = JSON.parse(fs.readFileSync(path.join(out, 'talk_ref.json'), 'utf8'));
const genRef = JSON.parse(fs.readFileSync(genRefPath, 'utf8'));

function loadHexWords(filePath) {
  return fs
    .readFileSync(filePath, 'utf8')
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((h) => Number.parseInt(h, 16) >>> 0);
}

const fullKeys = ['rst', 'start', 'ch_valid', 'ch', 'done'];
const zoomKeys = [
  'rst',
  'start',
  'ch_valid',
  'ch',
  'dut.state',
  'dut.lfsr',
  'dut.esum',
  'dut.y1',
  'dut.best',
];
const tracedSignals = new Set([...fullKeys, ...zoomKeys]);

const elab = elaborate(parse(designSrc + '\n' + tbSrc));
const kernel = new Kernel(elab, { trace: tracedSignals });

// Populate the $readmemh ROM tables in the browser-safe kernel before t=0 runs
const romFiles = {
  'dut.wmem': wHexPath,
  'dut.elut': path.join(out, 'talk_lm_elut.hex'),
  'dut.rlut': path.join(out, 'talk_lm_rlut.hex'),
  'dut.glut': path.join(out, 'talk_lm_glut.hex'),
};
for (const [memName, hexPath] of Object.entries(romFiles)) {
  const mem = kernel.M[memName];
  if (!mem) {
    throw new Error(
      `memory ${memName} not found; available: ${Object.keys(kernel.M).join(', ')}`,
    );
  }
  const words = loadHexWords(hexPath);
  if (words.length !== mem.size) {
    throw new Error(`${path.basename(hexPath)}: expected ${mem.size} words, got ${words.length}`);
  }
  for (let i = 0; i < words.length; i++) {
    mem.data[i] = words[i];
  }
}

const t0 = performance.now();
const endTime = kernel.run(400_000_000);
const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);

const nonReadmemWarnings = kernel.warnings.filter((w) => !w.includes('$readmemh'));
if (nonReadmemWarnings.length) {
  console.warn('warnings:', nonReadmemWarnings);
}

const okLine = kernel.output.find((l) => /^STORY OK:/.test(l));
if (!okLine) {
  throw new Error(
    `talk_lm simulation failed at t=${endTime}: ${JSON.stringify(kernel.output)}`,
  );
}

// Reconstruct emitted characters directly from kernel change lists at ch_valid pulses
function valueAt(changes, t) {
  let lo = 0;
  let hi = changes.length - 1;
  let ans = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (changes[mid][0] <= t) {
      ans = changes[mid][1];
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
}

const chValidChanges = kernel.changes.get('ch_valid') ?? [];
const chChanges = kernel.changes.get('ch') ?? [];
const lfsrChanges = kernel.changes.get('dut.lfsr') ?? [];
const bestChanges = kernel.changes.get('dut.best') ?? [];

const emissions = [];
for (const [t, v] of chValidChanges) {
  if (v === 1) {
    const idx = valueAt(chChanges, t);
    const lfsr = valueAt(lfsrChanges, t);
    const bestRaw = valueAt(bestChanges, t);
    const best = bestRaw >= 0x80000000 ? bestRaw - 0x100000000 : bestRaw;
    emissions.push({
      time: t,
      index: idx,
      char: talkRef.chars[idx],
      lfsr,
      best,
    });
  }
}

const emittedText = emissions.map((e) => e.char).join('');
const expectedText = genRef.story.slice(0, emissions.length);
if (emissions.length !== 40 || emittedText !== expectedText) {
  throw new Error(
    `story mismatch: got ${JSON.stringify(emittedText)} (${emissions.length}), ` +
      `want ${JSON.stringify(expectedText)}`,
  );
}

console.log(
  `owaveform talk_lm: ${okLine} (${elapsedSec}s, ${endTime.toLocaleString()} sim units)\n` +
    `  [${genRef.prompt}]${emittedText}`,
);

if (traceOutArg !== 'none') {
  const zoomEnd = emissions[1] ? emissions[1].time + 40 : endTime;
  function clipChanges(changes, limit) {
    const outArr = [];
    for (const entry of changes) {
      if (entry[0] > limit) break;
      outArr.push(entry);
    }
    return outArr;
  }

  const tracePayload = {
    endTime,
    zoomEnd,
    prompt: genRef.prompt,
    expectedStoryPrefix: expectedText,
    emissions,
    fullChanges: Object.fromEntries(
      fullKeys.map((k) => [k, kernel.changes.get(k) ?? []]),
    ),
    zoomChanges: Object.fromEntries(
      zoomKeys.map((k) => [k, clipChanges(kernel.changes.get(k) ?? [], zoomEnd)]),
    ),
  };

  const tracePath = path.resolve(out, traceOutArg);
  fs.writeFileSync(tracePath, JSON.stringify(tracePayload));
  console.log(`wrote ${tracePath}`);
}
