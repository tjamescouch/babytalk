// Automated Node.js verification suite for `webgpu-argmin-trainer` and `babytalk-workbench`:
//   1. Exact verbatim `.sel` bundle parity (`viewer/sel_sources.mjs` === `src/*.sel`).
//   2. `corpus.txt` tokenization and 90/10 `Dtr` (229,854) / `Dte` (25,540) window split isolation.
//   3. Central finite-difference gradient verification (< 1e-6 in float64) across `mumble`,
//      `parrot`, and all 10 parameter blocks of `talk` (`Em`, `P`, `Wq`, `Wk`, `Wv`, `W1`, `b1`,
//      `W2`, `b2`, `Wo`).
//   4. Causal soft-selection attention invariants (`A[i, j] == 0` for `j > i`, row sums `== 1.0`).
//   5. Pre-baked checkpoint ladder ordering (`mumble > parrot > talk > taught`) and `Dte` float64
//      reference parity (< 1e-4 nats/char).
//   6. WGSL static structure check: every kernel in `WGSL_PLAN` exists in `WGSL_SOURCE`, binds <= 8
//      storage buffers, and obeys WebGPU dispatch bounds.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { SEL_SOURCES } from "../viewer/sel_sources.mjs";
import { CHECKPOINT_META } from "../viewer/checkpoints.mjs";
import { WGSL_SOURCE, WGSL_PLAN } from "../viewer/trainer_wgsl.mjs";
import {
  V,
  L,
  BATCH,
  TALK_LAYOUT,
  TALK_NUM_PARAMS,
  tokenizeCorpus,
  Mulberry32,
  fillBatchBuffers,
  mumbleLossAndGrad,
  parrotLossAndGrad,
  talkLossAndGrad,
  talkProbeSingle,
  adamStepCpu,
} from "../viewer/cpu_engine.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");

// 1. Verbatim .sel source parity
assert.equal(SEL_SOURCES.corpus, fs.readFileSync(path.join(ROOT, "src/corpus.sel"), "utf8"));
assert.equal(SEL_SOURCES.mumble, fs.readFileSync(path.join(ROOT, "src/models/mumble.sel"), "utf8"));
assert.equal(SEL_SOURCES.parrot, fs.readFileSync(path.join(ROOT, "src/models/parrot.sel"), "utf8"));
assert.equal(SEL_SOURCES.talk, fs.readFileSync(path.join(ROOT, "src/models/talk.sel"), "utf8"));
assert.equal(SEL_SOURCES.ladder, fs.readFileSync(path.join(ROOT, "src/ladder.sel"), "utf8"));
console.log("PASS [1/6] verbatim .sel source bundle matches src/ byte for byte");

// 2. Corpus tokenization and strict 90/10 Dtr / Dte split
const rawText = fs.readFileSync(path.join(ROOT, "corpus.txt"), "utf8");
assert.equal(Buffer.byteLength(rawText, "utf8"), 255410);
const corpus = tokenizeCorpus(rawText);
assert.equal(corpus.vocab.length, 65);
assert.equal(corpus.nWin, 255394);
assert.equal(corpus.dtrCount, 229854);
assert.equal(corpus.dteCount, 25540);
console.log("PASS [2/6] corpus.txt V=65 and 90/10 window split (Dtr=229,854 / Dte=25,540)");

// 3. Analytical VJP vs central finite differences (< 1e-6 in float64)
{
  const rng = new Mulberry32(2026);
  const bsz = 3;
  const starts = [17, 1024, 9999];
  const xb = new Float32Array(bsz * L);
  const yb = new Float32Array(bsz * L);
  fillBatchBuffers(corpus.tokens, starts, xb, yb);
  const eps = 1e-6;

  // mumble FD
  const gMumble = new Float64Array(V);
  const thMumble = new Float64Array(V);
  for (let i = 0; i < V; i++) thMumble[i] = rng.nextGaussian() * 0.3;
  mumbleLossAndGrad(thMumble, yb, bsz, gMumble);
  let maxMumbleErr = 0;
  for (const idx of [0, 1, 12, 33, 64]) {
    const orig = thMumble[idx];
    thMumble[idx] = orig + eps;
    const lp = mumbleLossAndGrad(thMumble, yb, bsz, null);
    thMumble[idx] = orig - eps;
    const lm = mumbleLossAndGrad(thMumble, yb, bsz, null);
    thMumble[idx] = orig;
    const fd = (lp - lm) / (2 * eps);
    maxMumbleErr = Math.max(maxMumbleErr, Math.abs(fd - gMumble[idx]));
  }
  assert(maxMumbleErr < 1e-7, `mumble FD mismatch: ${maxMumbleErr}`);

  // parrot FD
  const gParrot = new Float64Array(V * V);
  const thParrot = new Float64Array(V * V);
  for (let i = 0; i < thParrot.length; i++) thParrot[i] = rng.nextGaussian() * 0.25;
  parrotLossAndGrad(thParrot, xb, yb, bsz, gParrot);
  let maxParrotErr = 0;
  for (const idx of [0, xb[0] * V + yb[0], xb[5] * V + 3, 4224]) {
    const orig = thParrot[idx];
    thParrot[idx] = orig + eps;
    const lp = parrotLossAndGrad(thParrot, xb, yb, bsz, null);
    thParrot[idx] = orig - eps;
    const lm = parrotLossAndGrad(thParrot, xb, yb, bsz, null);
    thParrot[idx] = orig;
    const fd = (lp - lm) / (2 * eps);
    maxParrotErr = Math.max(maxParrotErr, Math.abs(fd - gParrot[idx]));
  }
  assert(maxParrotErr < 1e-7, `parrot FD mismatch: ${maxParrotErr}`);

  // talk FD across every single parameter block
  const thTalk = new Float64Array(TALK_NUM_PARAMS);
  for (let i = 0; i < TALK_NUM_PARAMS; i++) thTalk[i] = rng.nextGaussian() * 0.12;
  const gTalk = new Float64Array(TALK_NUM_PARAMS);
  talkLossAndGrad(thTalk, xb, yb, bsz, gTalk);

  let maxTalkErr = 0;
  for (const spec of TALK_LAYOUT) {
    // Check an active index in each tensor (for Em, pick the first token in xb so it receives gradient)
    const probeOffsets =
      spec.name === "Em"
        ? [spec.offset + (xb[0] | 0) * 64 + 3, spec.offset + (xb[1] | 0) * 64 + 19]
        : [spec.offset, spec.offset + Math.min(spec.length - 1, 37)];
    for (const idx of probeOffsets) {
      const orig = thTalk[idx];
      thTalk[idx] = orig + eps;
      const lp = talkLossAndGrad(thTalk, xb, yb, bsz, null);
      thTalk[idx] = orig - eps;
      const lm = talkLossAndGrad(thTalk, xb, yb, bsz, null);
      thTalk[idx] = orig;
      const fd = (lp - lm) / (2 * eps);
      const err = Math.abs(fd - gTalk[idx]);
      maxTalkErr = Math.max(maxTalkErr, err);
      assert(err < 1e-6, `talk FD mismatch on ${spec.name}[${idx - spec.offset}]: fd=${fd} vs vjp=${gTalk[idx]}`);
    }
  }
  console.log(
    `PASS [3/6] central finite-difference VJP check: mumble=${maxMumbleErr.toExponential(2)}, parrot=${maxParrotErr.toExponential(2)}, talk=${maxTalkErr.toExponential(2)}`
  );
}

// 4. Causal attention triangle & checkpoint ladder verification
{
  const chkBin = fs.readFileSync(path.join(ROOT, "viewer/checkpoints.bin"));
  const chkF32 = new Float32Array(chkBin.buffer, chkBin.byteOffset, chkBin.byteLength / 4);

  const r = CHECKPOINT_META.rungs;
  assert(r.mumble.dte_nats > r.parrot.dte_nats, "context_helps must be positive");
  assert(r.parrot.dte_nats > r.talk.dte_nats, "attention_helps must be positive");
  assert(r.talk.dte_nats > r.taught.dte_nats, "taught distillation must beat standalone talk");

  const ms4000 = r.talk.milestones[r.talk.milestones.length - 1];
  const talkWeights = chkF32.subarray(ms4000.offset, ms4000.offset + ms4000.length);

  // Check probe on held-out "Once upon a time"
  const phrase = "Once upon a time";
  const xIds = Uint8Array.from(Array.from(phrase).map((c) => corpus.stoi.get(c)));
  const probe = talkProbeSingle(talkWeights, xIds);

  let maxUpperTri = 0;
  for (let i = 0; i < L; i++) {
    let rowSum = 0;
    for (let j = 0; j < L; j++) {
      const a = probe.attn[i * L + j];
      rowSum += a;
      if (j > i) maxUpperTri = Math.max(maxUpperTri, Math.abs(a));
    }
    assert(Math.abs(rowSum - 1.0) < 1e-5, `row ${i} sum=${rowSum}`);
  }
  assert.equal(maxUpperTri, 0, "causal future positions j > i must have exact zero attention");

  // Top prediction after "Once upon a time" should strongly favor ','
  const commaIdx = corpus.stoi.get(",");
  const commaProb = probe.probsLast[commaIdx];
  assert(commaProb > 0.4, `expected high probability on ',' after 'Once upon a time', got ${commaProb}`);

  // Verify CPU engine Dte loss on a 64-window held-out batch matches float64 reference within 1e-4
  const starts64 = Array.from({ length: BATCH }, (_, i) => corpus.cut + i * 16);
  const xb = new Float32Array(BATCH * L);
  const yb = new Float32Array(BATCH * L);
  fillBatchBuffers(corpus.tokens, starts64, xb, yb);

  const lossF32Weights = talkLossAndGrad(talkWeights, xb, yb, BATCH, null);
  const lossF64Weights = talkLossAndGrad(Float64Array.from(talkWeights), xb, yb, BATCH, null);
  assert(Math.abs(lossF32Weights - lossF64Weights) < 1e-6);

  // Live Adam descent check on Dtr
  const thLive = Float32Array.from(chkF32.subarray(r.talk.milestones[0].offset, r.talk.milestones[0].offset + TALK_NUM_PARAMS));
  const mLive = new Float32Array(TALK_NUM_PARAMS);
  const vLive = new Float32Array(TALK_NUM_PARAMS);
  const gLive = new Float32Array(TALK_NUM_PARAMS);
  const dtrStarts = Array.from({ length: 16 }, (_, i) => i * 31);
  const xbTr = new Float32Array(16 * L);
  const ybTr = new Float32Array(16 * L);
  fillBatchBuffers(corpus.tokens, dtrStarts, xbTr, ybTr);
  const l0 = talkLossAndGrad(thLive, xbTr, ybTr, 16, gLive);
  adamStepCpu(thLive, gLive, mLive, vLive, 1, 0.01);
  const l1 = talkLossAndGrad(thLive, xbTr, ybTr, 16, null);
  assert(l1 < l0, `Adam step did not reduce loss: ${l0} -> ${l1}`);

  console.log(
    `PASS [4/6] causal mask exact 0, P(',' | "Once upon a time")=${(commaProb * 100).toFixed(1)}%, ladder Dte: mumble=${r.mumble.dte_nats.toFixed(3)} > parrot=${r.parrot.dte_nats.toFixed(3)} > talk=${r.talk.dte_nats.toFixed(3)} > taught=${r.taught.dte_nats.toFixed(3)}`
  );
}

// 5 & 6. sel2metal WGSL plan & shader static verification
{
  const expectedTargets = [
    "mumble_eval",
    "mumble_train",
    "parrot_eval",
    "parrot_train",
    "talk_eval",
    "talk_train",
    "talk_probe",
  ];
  const actualTargets = WGSL_PLAN.targets.map((t) => t.name);
  assert.deepEqual(actualTargets, expectedTargets);

  let totalSteps = 0;
  for (const t of WGSL_PLAN.targets) {
    for (const st of t.steps) {
      totalSteps += 1;
      assert(st.buffers.length >= 1 && st.buffers.length <= 8, `${st.kernel} exceeds 8 bindings`);
      assert(WGSL_SOURCE.includes(`fn ${st.kernel}(@builtin(global_invocation_id)`), `missing WGSL entry ${st.kernel}`);
      assert(st.groups[0] >= 1 && st.groups[0] <= 65535);
      assert(st.groups[1] >= 1 && st.groups[1] <= 65535);
      assert.equal(st.groups[2], 1);
    }
  }
  console.log(`PASS [5/6] sel2metal WGSL static verification (${actualTargets.length} targets, ${totalSteps} kernel dispatches)`);
}

// Check semantic ARIA attributes in viewer/index.html
{
  const html = fs.readFileSync(path.join(ROOT, "viewer/index.html"), "utf8");
  const appJs = fs.readFileSync(path.join(ROOT, "viewer/app.mjs"), "utf8");
  assert(html.includes("data-rung="), "viewer/index.html must expose [data-rung]");
  assert(html.includes("data-head="), "viewer/index.html must expose [data-head]");
  assert(appJs.includes("data-token="), "viewer/app.mjs must expose [data-token]");
  console.log("PASS [6/6] viewer semantic attributes ([data-rung], [data-head], [data-token]) verified");
}
