// Dedicated Web Worker implementing `webgpu-argmin-trainer` (`owl/components/webgpu-argmin-trainer.md`).
// Executes sel2metal-lowered WebGPU WGSL forward, symbolic reverse-mode VJP, and bias-corrected Adam
// over `corpus.txt`, with pre-baked checkpoint scrubbing and deterministic Float32Array CPU fallback.

import { CHECKPOINT_META } from "./checkpoints.mjs";
import {
  V,
  L,
  BATCH,
  TALK_NUM_PARAMS,
  tokenizeCorpus,
  Mulberry32,
  initParams,
  fillBatchBuffers,
  mumbleLossAndGrad,
  parrotLossAndGrad,
  talkLossAndGrad,
  talkProbeSingle,
  adamStepCpu,
  sampleNextChar,
} from "./cpu_engine.mjs";
import { WebGpuSelEngine } from "./gpu_engine.mjs";

const state = {
  ready: false,
  corpus: null, // { vocab, stoi, tokens, nWin, cut, dtrCount, dteCount }
  checkpointBlob: null, // Float32Array from checkpoints.bin
  gpu: null, // WebGpuSelEngine | null
  backendMode: "auto", // "auto" | "webgpu" | "cpu"
  activeBackend: "cpu", // "webgpu" | "cpu"
  adapterLabel: "CPU Float32Array",
  gpuNeedsSync: true,

  rung: "talk", // "mumble" | "parrot" | "talk" | "taught"
  playing: false,
  step: 4000,
  lr: 0.01,
  cpuBatchSize: 16,
  rng: new Mulberry32(0xACE1),
  sampleSeed: 0xACE1,
  temperature: 0.8,
  probeText: "Once upon a time",
  sampleLen: 120,

  // Host-mirrored active model parameters & Adam moments (survives GPU device.lost)
  theta: new Float32Array(TALK_NUM_PARAMS),
  m: new Float32Array(TALK_NUM_PARAMS),
  v: new Float32Array(TALK_NUM_PARAMS),

  // Telemetry ring
  dtrHistory: [], // [{ step, loss }]
  dteHistory: [], // [{ step, loss }]
  lastDtrLoss: null,
  lastDteLoss: null,
  stepsPerSec: 0,

  // Fixed 8-batch (512-window = 8,192-char) held-out Dte evaluation slice (strictly indices >= cut)
  dteEvalBatches: [],
  loopBusy: false,
};

function post(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

function defaultLrForRung(rung) {
  if (rung === "mumble" || rung === "parrot") return 0.1;
  if (rung === "taught") return 0.005;
  return 0.01;
}

function paramSizeForRung(rung) {
  if (rung === "mumble") return V;
  if (rung === "parrot") return V * V;
  return TALK_NUM_PARAMS;
}

function kernelRungName(rung) {
  return rung === "taught" ? "talk" : rung;
}

function buildDteEvalBatches() {
  const { tokens, cut, dteCount } = state.corpus;
  const numBatches = 8; // 8 * 64 = 512 held-out windows uniformly spanning Dte [cut .. nWin-1]
  state.dteEvalBatches = [];
  for (let b = 0; b < numBatches; b++) {
    const starts = new Int32Array(BATCH);
    for (let i = 0; i < BATCH; i++) {
      const frac = (b * BATCH + i) / (numBatches * BATCH - 1);
      const idx = cut + Math.min(dteCount - 1, Math.floor(frac * (dteCount - 1)));
      // Invariant: strictly held-out Dte index >= cut (229,854)
      starts[i] = idx;
    }
    const xb = new Float32Array(BATCH * L);
    const yb = new Float32Array(BATCH * L);
    fillBatchBuffers(tokens, starts, xb, yb);
    state.dteEvalBatches.push({ xb, yb });
  }
}

function sampleDtrBatch(bsz) {
  // Invariant: strictly reads training windows from Dtr (indices < cut = 229,854)
  const cut = state.corpus.cut;
  const starts = new Int32Array(bsz);
  for (let i = 0; i < bsz; i++) {
    starts[i] = state.rng.nextInt(cut);
  }
  const xb = new Float32Array(bsz * L);
  const yb = new Float32Array(bsz * L);
  fillBatchBuffers(state.corpus.tokens, starts, xb, yb);
  return { xb, yb, bsz };
}

async function fetchAsset(candidates, asArrayBuffer = false) {
  let lastErr = null;
  for (const url of candidates) {
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
      return asArrayBuffer ? await res.arrayBuffer() : await res.text();
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error("Failed to load static asset");
}

async function initGpuIfDesired() {
  if (state.backendMode === "cpu") {
    state.activeBackend = "cpu";
    state.adapterLabel = "CPU Float32Array (Manual)";
    postBackendStatus();
    return;
  }
  try {
    const gpu = await WebGpuSelEngine.create((lossInfo) => handleDeviceLost(lossInfo));
    if (gpu) {
      state.gpu = gpu;
      state.activeBackend = "webgpu";
      state.adapterLabel = gpu.adapterLabel;
      state.gpuNeedsSync = true;
    } else {
      state.gpu = null;
      state.activeBackend = "cpu";
      state.adapterLabel = "CPU Fallback (WebGPU unavailable)";
    }
  } catch (err) {
    state.gpu = null;
    state.activeBackend = "cpu";
    state.adapterLabel = `CPU Fallback (${err.message || "WGSL init failed"})`;
  }
  postBackendStatus();
}

async function handleDeviceLost(lossInfo) {
  const wasPlaying = state.playing;
  state.gpu = null;
  state.gpuNeedsSync = true;
  if (state.backendMode !== "cpu") {
    try {
      const recovered = await WebGpuSelEngine.create((info) => handleDeviceLost(info));
      if (recovered) {
        state.gpu = recovered;
        state.activeBackend = "webgpu";
        state.adapterLabel = `${recovered.adapterLabel} (Recovered)`;
        postBackendStatus(`WebGPU device recovered at step ${state.step}`);
        if (wasPlaying) scheduleTrainLoop();
        return;
      }
    } catch {
      // fall through to CPU fallback
    }
  }
  state.activeBackend = "cpu";
  state.adapterLabel = `CPU Fallback (GPU lost: ${lossInfo?.message || "reset"})`;
  postBackendStatus("GPU device lost mid-training; resumed seamlessly on CPU Float32Array");
  if (wasPlaying) scheduleTrainLoop();
}

function postBackendStatus(notice = null) {
  post("backend-status", {
    backend: state.activeBackend,
    backendMode: state.backendMode,
    adapterLabel: state.adapterLabel,
    webgpuAvailable: Boolean(state.gpu),
    notice,
  });
}

function loadCheckpointWeights(rung, targetStep = null) {
  const D = paramSizeForRung(rung);
  state.theta = new Float32Array(D);
  state.m = new Float32Array(D);
  state.v = new Float32Array(D);
  state.gpuNeedsSync = true;

  if (!state.checkpointBlob) {
    state.theta.set(initParams(kernelRungName(rung), 42));
    state.step = 0;
    return null;
  }

  if (rung === "mumble" || rung === "parrot" || rung === "taught") {
    const meta = CHECKPOINT_META.rungs[rung];
    if (targetStep === 0 && rung !== "taught") {
      state.theta.set(initParams(rung, 42));
      state.step = 0;
      state.dtrHistory = [];
      state.dteHistory = [];
      return null;
    }
    state.theta.set(state.checkpointBlob.subarray(meta.offset, meta.offset + meta.length));
    state.step = meta.steps;
    state.lastDtrLoss = meta.dtr_nats;
    state.lastDteLoss = meta.dte_nats;
    state.dtrHistory = [{ step: meta.steps, loss: meta.dtr_nats }];
    state.dteHistory = [{ step: meta.steps, loss: meta.dte_nats }];
    return meta;
  }

  // talk milestones
  const milestones = CHECKPOINT_META.rungs.talk.milestones;
  let chosen = milestones[milestones.length - 1];
  if (typeof targetStep === "number") {
    let bestDist = Infinity;
    for (const ms of milestones) {
      const dist = Math.abs(ms.step - targetStep);
      if (dist < bestDist) {
        bestDist = dist;
        chosen = ms;
      }
    }
  }
  if (chosen.step === 0 && targetStep === 0) {
    state.theta.set(state.checkpointBlob.subarray(chosen.offset, chosen.offset + chosen.length));
  } else {
    state.theta.set(state.checkpointBlob.subarray(chosen.offset, chosen.offset + chosen.length));
  }
  state.step = chosen.step;
  state.lastDtrLoss = chosen.dtr_nats;
  state.lastDteLoss = chosen.dte_nats;

  // Populate historical curve up to `chosen.step` so the phosphor trace immediately shows trajectory
  state.dtrHistory = milestones
    .filter((ms) => ms.step <= chosen.step)
    .map((ms) => ({ step: ms.step, loss: ms.dtr_nats }));
  state.dteHistory = milestones
    .filter((ms) => ms.step <= chosen.step)
    .map((ms) => ({ step: ms.step, loss: ms.dte_nats }));
  return chosen;
}

async function evaluateDteLoss() {
  const kRung = kernelRungName(state.rung);
  if (state.activeBackend === "webgpu" && state.gpu && !state.gpu.lost) {
    const targetName = `${kRung}_eval`;
    state.gpu.writeInput(targetName, `theta_${kRung}`, state.theta);
    let sum = 0.0;
    for (const b of state.dteEvalBatches) {
      const inputs = kRung === "mumble" ? { yb: b.yb } : { xb: b.xb, yb: b.yb };
      const out = await state.gpu.runTarget(targetName, inputs);
      sum += out[0];
    }
    return sum / state.dteEvalBatches.length;
  }

  // CPU fallback
  let sum = 0.0;
  for (const b of state.dteEvalBatches) {
    if (kRung === "mumble") {
      sum += mumbleLossAndGrad(state.theta, b.yb, BATCH, null);
    } else if (kRung === "parrot") {
      sum += parrotLossAndGrad(state.theta, b.xb, b.yb, BATCH, null);
    } else {
      sum += talkLossAndGrad(state.theta, b.xb, b.yb, BATCH, null);
    }
  }
  return sum / state.dteEvalBatches.length;
}

function sanitizeWindow(rawPrompt) {
  const { vocab, stoi } = state.corpus;
  const spaceIdx = stoi.get(" ") ?? 0;
  const unsupported = [];
  const cleanChars = [];
  for (let i = 0; i < rawPrompt.length; i++) {
    const ch = rawPrompt[i];
    if (stoi.has(ch)) {
      cleanChars.push(ch);
    } else {
      unsupported.push({ index: i, char: ch });
      const lower = ch.toLowerCase();
      if (stoi.has(lower)) cleanChars.push(lower);
    }
  }
  let cleanStr = cleanChars.join("");
  if (cleanStr.length === 0) cleanStr = "Once upon a time";
  if (cleanStr.length < L) {
    cleanStr = cleanStr.padStart(L, vocab[spaceIdx]);
  } else if (cleanStr.length > L) {
    cleanStr = cleanStr.slice(cleanStr.length - L);
  }
  const ids = new Uint8Array(L);
  const idsF32 = new Float32Array(L);
  for (let i = 0; i < L; i++) {
    const id = stoi.get(cleanStr[i]) ?? spaceIdx;
    ids[i] = id;
    idsF32[i] = id;
  }
  return { windowStr: cleanStr, ids, idsF32, unsupported };
}

function nextCharDistributionCpu(kRung, theta, windowIds) {
  if (kRung === "mumble") {
    const logits = Float32Array.from(theta);
    let mx = logits[0];
    for (let i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    const probs = new Float32Array(V);
    let s = 0.0;
    for (let i = 0; i < V; i++) {
      probs[i] = Math.exp(logits[i] - mx);
      s += probs[i];
    }
    for (let i = 0; i < V; i++) probs[i] /= s;
    return { logits, probs, attn: null, scores: null };
  }
  if (kRung === "parrot") {
    const lastTok = windowIds[L - 1];
    const base = lastTok * V;
    const logits = theta.slice(base, base + V);
    let mx = logits[0];
    for (let i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    const probs = new Float32Array(V);
    let s = 0.0;
    for (let i = 0; i < V; i++) {
      probs[i] = Math.exp(logits[i] - mx);
      s += probs[i];
    }
    for (let i = 0; i < V; i++) probs[i] /= s;
    return { logits, probs, attn: null, scores: null };
  }
  const pr = talkProbeSingle(theta, windowIds);
  const lastLogits = pr.logits.slice((L - 1) * V, L * V);
  return { logits: lastLogits, probs: pr.probsLast, attn: pr.attn, scores: pr.scores };
}

async function emitProbeAndSample(streamTokens = false) {
  if (!state.corpus) return;
  const { windowStr, ids, idsF32, unsupported } = sanitizeWindow(state.probeText);
  const kRung = kernelRungName(state.rung);

  let attn = null;
  let scores = null;
  let probs = null;
  let lastLogits = null;

  if (kRung === "talk" && state.activeBackend === "webgpu" && state.gpu && !state.gpu.lost) {
    try {
      const out = await state.gpu.runTarget("talk_probe", {
        theta_talk: state.theta,
        xp: idsF32,
      });
      attn = out.slice(0, L * L);
      const allLogits = out.slice(L * L, L * L + L * V);
      lastLogits = allLogits.slice((L - 1) * V, L * V);
      probs = new Float32Array(V);
      let mx = lastLogits[0];
      for (let c = 1; c < V; c++) if (lastLogits[c] > mx) mx = lastLogits[c];
      let s = 0.0;
      for (let c = 0; c < V; c++) {
        probs[c] = Math.exp(lastLogits[c] - mx);
        s += probs[c];
      }
      for (let c = 0; c < V; c++) probs[c] /= s;
      // Dot-product pre-softmax scores for hover readout
      scores = talkProbeSingle(state.theta, ids).scores;
    } catch {
      const cpuRes = nextCharDistributionCpu(kRung, state.theta, ids);
      attn = cpuRes.attn;
      scores = cpuRes.scores;
      probs = cpuRes.probs;
      lastLogits = cpuRes.logits;
    }
  } else {
    const cpuRes = nextCharDistributionCpu(kRung, state.theta, ids);
    attn = cpuRes.attn;
    scores = cpuRes.scores;
    probs = cpuRes.probs;
    lastLogits = cpuRes.logits;
  }

  // Parrot 65x65 row-softmax transition matrix when parrot is active
  let parrotMatrix = null;
  if (kRung === "parrot") {
    parrotMatrix = new Float32Array(V * V);
    for (let r = 0; r < V; r++) {
      const b = r * V;
      let mx = state.theta[b];
      for (let c = 1; c < V; c++) if (state.theta[b + c] > mx) mx = state.theta[b + c];
      let s = 0.0;
      for (let c = 0; c < V; c++) {
        const e = Math.exp(state.theta[b + c] - mx);
        parrotMatrix[b + c] = e;
        s += e;
      }
      for (let c = 0; c < V; c++) parrotMatrix[b + c] /= s;
    }
  }

  // Autoregressive story continuation from fixed seed so readers watch identical prompt evolve
  const rng = new Mulberry32(state.sampleSeed);
  const win = Uint8Array.from(ids);
  const vocab = state.corpus.vocab;
  let generated = "";

  for (let n = 0; n < state.sampleLen; n++) {
    const dist = nextCharDistributionCpu(kRung, state.theta, win);
    const nextId = sampleNextChar(dist.probs, state.temperature, rng, dist.logits);
    const ch = vocab[nextId];
    generated += ch;
    for (let i = 0; i < L - 1; i++) win[i] = win[i + 1];
    win[L - 1] = nextId;
    if (streamTokens && (n % 12 === 11 || n === state.sampleLen - 1)) {
      post("sample-token", {
        rung: state.rung,
        step: state.step,
        prompt: windowStr,
        generated,
        done: n === state.sampleLen - 1,
      });
    }
  }

  post("probe-frame", {
    rung: state.rung,
    step: state.step,
    windowStr,
    unsupported,
    attn: attn ? Array.from(attn) : null,
    scores: scores ? Array.from(scores) : null,
    probs: Array.from(probs),
    logits: Array.from(lastLogits),
    parrotMatrix: parrotMatrix ? Array.from(parrotMatrix) : null,
    samplePrompt: windowStr,
    sampleText: generated,
  });
}

function postTelemetry() {
  const mumbleRef = CHECKPOINT_META.rungs.mumble.dte_nats;
  const parrotRef = CHECKPOINT_META.rungs.parrot.dte_nats;
  const activeDte = state.lastDteLoss ?? state.lastDtrLoss ?? 4.174;
  post("telemetry", {
    rung: state.rung,
    playing: state.playing,
    step: state.step,
    lr: state.lr,
    backend: state.activeBackend,
    adapterLabel: state.adapterLabel,
    stepsPerSec: state.stepsPerSec,
    dtrLoss: state.lastDtrLoss,
    dteLoss: state.lastDteLoss,
    dtrBits: state.lastDtrLoss != null ? state.lastDtrLoss / Math.LN2 : null,
    dteBits: state.lastDteLoss != null ? state.lastDteLoss / Math.LN2 : null,
    dtrHistory: state.dtrHistory,
    dteHistory: state.dteHistory,
    contextHelps: mumbleRef - parrotRef,
    attentionHelps: parrotRef - activeDte,
    beatsMumble: activeDte < mumbleRef,
    beatsParrot: activeDte < parrotRef,
  });
}

async function executeTrainSteps(numSteps) {
  const kRung = kernelRungName(state.rung);
  const t0 = performance.now();

  if (state.activeBackend === "webgpu" && state.gpu && !state.gpu.lost) {
    const batches = [];
    for (let s = 0; s < numSteps; s++) batches.push(sampleDtrBatch(BATCH));
    const { losses } = await state.gpu.runTrainBurst(
      kRung,
      state.theta,
      state.m,
      state.v,
      batches,
      state.step,
      state.lr,
      state.gpuNeedsSync
    );
    state.gpuNeedsSync = false;
    for (let s = 0; s < numSteps; s++) {
      state.step += 1;
      const lossVal = Number(losses[s]);
      state.lastDtrLoss = lossVal;
      if (state.step <= 30 || state.step % 4 === 0 || s === numSteps - 1) {
        state.dtrHistory.push({ step: state.step, loss: lossVal });
      }
    }
  } else {
    // Deterministic Float32Array CPU mini-batch engine
    const bsz = kRung === "talk" ? state.cpuBatchSize : BATCH;
    const grad = new Float32Array(state.theta.length);
    for (let s = 0; s < numSteps; s++) {
      const { xb, yb } = sampleDtrBatch(bsz);
      let lossVal = 0.0;
      if (kRung === "mumble") {
        lossVal = mumbleLossAndGrad(state.theta, yb, bsz, grad);
      } else if (kRung === "parrot") {
        lossVal = parrotLossAndGrad(state.theta, xb, yb, bsz, grad);
      } else {
        lossVal = talkLossAndGrad(state.theta, xb, yb, bsz, grad);
      }
      state.step += 1;
      adamStepCpu(state.theta, grad, state.m, state.v, state.step, state.lr);
      state.lastDtrLoss = lossVal;
      state.dtrHistory.push({ step: state.step, loss: lossVal });
    }
    state.gpuNeedsSync = true;
  }

  if (state.dtrHistory.length > 900) {
    state.dtrHistory = state.dtrHistory.filter((_, idx, arr) => idx % 2 === 0 || idx === arr.length - 1);
  }

  const dtSec = Math.max(1e-4, (performance.now() - t0) / 1000.0);
  const instRate = numSteps / dtSec;
  state.stepsPerSec = state.stepsPerSec > 0 ? 0.7 * state.stepsPerSec + 0.3 * instRate : instRate;
}

async function scheduleTrainLoop() {
  if (state.loopBusy || !state.playing || !state.ready) return;
  state.loopBusy = true;
  try {
    let iter = 0;
    while (state.playing) {
      const kRung = kernelRungName(state.rung);
      const burst =
        state.activeBackend === "webgpu"
          ? kRung === "talk"
            ? 8
            : 20
          : kRung === "talk"
            ? 2
            : 12;

      await executeTrainSteps(burst);
      iter += 1;

      const shouldEvalDte =
        state.step <= 24 ||
        iter % (state.activeBackend === "webgpu" ? 4 : 6) === 0;

      if (shouldEvalDte) {
        const dte = await evaluateDteLoss();
        state.lastDteLoss = dte;
        state.dteHistory.push({ step: state.step, loss: dte });
      }

      postTelemetry();

      if (iter % 3 === 1) {
        await emitProbeAndSample(false);
      }

      // Yield to worker message queue so pause/scrub/probe edits remain instantaneous
      await new Promise((r) => setTimeout(r, 0));
    }
  } catch (err) {
    state.playing = false;
    post("error", { message: err?.message || String(err) });
    postTelemetry();
  } finally {
    state.loopBusy = false;
  }
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  try {
    switch (msg.type) {
      case "init": {
        const corpusUrlCandidates = msg.corpusUrls || ["../corpus.txt", "./corpus.txt"];
        const chkUrlCandidates = msg.checkpointUrls || ["./checkpoints.bin", "viewer/checkpoints.bin"];

        const [rawText, chkBuf] = await Promise.all([
          fetchAsset(corpusUrlCandidates, false),
          fetchAsset(chkUrlCandidates, true),
        ]);

        state.corpus = tokenizeCorpus(rawText);
        state.checkpointBlob = new Float32Array(chkBuf);
        buildDteEvalBatches();

        if (msg.backendMode) state.backendMode = msg.backendMode;
        await initGpuIfDesired();

        state.rung = msg.initialRung || "talk";
        state.lr = defaultLrForRung(state.rung);
        const initialStep = typeof msg.initialStep === "number" ? msg.initialStep : 4000;
        loadCheckpointWeights(state.rung, initialStep);
        if (state.lastDteLoss == null) {
          state.lastDteLoss = await evaluateDteLoss();
          state.lastDtrLoss = state.lastDteLoss;
          state.dtrHistory = [{ step: state.step, loss: state.lastDtrLoss }];
          state.dteHistory = [{ step: state.step, loss: state.lastDteLoss }];
        }
        state.ready = true;

        post("initialized", {
          vocab: state.corpus.vocab,
          vocabSize: state.corpus.vocab.length,
          dtrWindows: state.corpus.dtrCount,
          dteWindows: state.corpus.dteCount,
          checkpointMeta: CHECKPOINT_META,
          backend: state.activeBackend,
          adapterLabel: state.adapterLabel,
        });
        postTelemetry();
        await emitProbeAndSample(true);
        break;
      }

      case "select-rung": {
        state.playing = false;
        state.rung = msg.rung || "talk";
        state.lr = defaultLrForRung(state.rung);
        state.stepsPerSec = 0;
        const targetStep =
          typeof msg.step === "number"
            ? msg.step
            : state.rung === "talk"
              ? 4000
              : CHECKPOINT_META.rungs[state.rung]?.steps ?? 0;
        loadCheckpointWeights(state.rung, targetStep);
        if (state.lastDteLoss == null) {
          const dte = await evaluateDteLoss();
          state.lastDteLoss = dte;
          state.lastDtrLoss = dte;
          state.dtrHistory = [{ step: state.step, loss: dte }];
          state.dteHistory = [{ step: state.step, loss: dte }];
        }
        postTelemetry();
        await emitProbeAndSample(true);
        break;
      }

      case "scrub-checkpoint": {
        state.playing = false;
        state.stepsPerSec = 0;
        const stepReq = Number(msg.step ?? 0);
        if (state.rung === "taught" && stepReq < 4000) {
          state.rung = "talk";
          state.lr = defaultLrForRung("talk");
        }
        loadCheckpointWeights(state.rung, stepReq);
        if (state.lastDteLoss == null) {
          const dte = await evaluateDteLoss();
          state.lastDteLoss = dte;
          state.lastDtrLoss = dte;
          state.dtrHistory = [{ step: state.step, loss: dte }];
          state.dteHistory = [{ step: state.step, loss: dte }];
        }
        postTelemetry();
        await emitProbeAndSample(false);
        break;
      }

      case "reset-random": {
        state.playing = false;
        state.stepsPerSec = 0;
        if (state.rung === "taught") {
          state.rung = "talk";
        }
        state.lr = defaultLrForRung(state.rung);
        const kRung = kernelRungName(state.rung);
        if (state.rung === "talk" && state.checkpointBlob) {
          loadCheckpointWeights("talk", 0);
        } else {
          const D = paramSizeForRung(state.rung);
          state.theta = initParams(kRung, msg.seed ?? 42);
          state.m = new Float32Array(D);
          state.v = new Float32Array(D);
          state.step = 0;
          state.gpuNeedsSync = true;
          const dte = await evaluateDteLoss();
          state.lastDtrLoss = dte;
          state.lastDteLoss = dte;
          state.dtrHistory = [{ step: 0, loss: dte }];
          state.dteHistory = [{ step: 0, loss: dte }];
        }
        postTelemetry();
        await emitProbeAndSample(false);
        if (msg.autoPlay) {
          state.playing = true;
          postTelemetry();
          scheduleTrainLoop();
        }
        break;
      }

      case "play": {
        if (!state.ready) break;
        if (msg.fromZero) {
          if (state.rung === "taught") state.rung = "talk";
          state.lr = defaultLrForRung(state.rung);
          loadCheckpointWeights(state.rung, 0);
          if (state.lastDteLoss == null) {
            const dte = await evaluateDteLoss();
            state.lastDtrLoss = dte;
            state.lastDteLoss = dte;
            state.dtrHistory = [{ step: 0, loss: dte }];
            state.dteHistory = [{ step: 0, loss: dte }];
          }
          await emitProbeAndSample(false);
        }
        state.playing = true;
        postTelemetry();
        scheduleTrainLoop();
        break;
      }

      case "pause": {
        state.playing = false;
        state.stepsPerSec = 0;
        postTelemetry();
        break;
      }

      case "step": {
        if (!state.ready) break;
        state.playing = false;
        const count = Math.max(1, Number(msg.count || 1));
        await executeTrainSteps(count);
        const dte = await evaluateDteLoss();
        state.lastDteLoss = dte;
        state.dteHistory.push({ step: state.step, loss: dte });
        postTelemetry();
        await emitProbeAndSample(false);
        break;
      }

      case "set-hyperparams": {
        if (typeof msg.lr === "number" && msg.lr > 0) state.lr = msg.lr;
        if (typeof msg.temperature === "number" && msg.temperature >= 0) {
          state.temperature = msg.temperature;
        }
        if (typeof msg.sampleSeed === "number") state.sampleSeed = msg.sampleSeed >>> 0;
        if (typeof msg.cpuBatchSize === "number" && msg.cpuBatchSize >= 4) {
          state.cpuBatchSize = msg.cpuBatchSize | 0;
        }
        if (msg.backendMode && msg.backendMode !== state.backendMode) {
          const wasPlaying = state.playing;
          state.playing = false;
          state.backendMode = msg.backendMode;
          if (state.backendMode === "cpu") {
            state.activeBackend = "cpu";
            state.adapterLabel = "CPU Float32Array (Manual)";
            postBackendStatus();
          } else {
            if (!state.gpu || state.gpu.lost) {
              await initGpuIfDesired();
            } else {
              state.activeBackend = "webgpu";
              state.adapterLabel = state.gpu.adapterLabel;
              state.gpuNeedsSync = true;
              postBackendStatus();
            }
          }
          if (wasPlaying) {
            state.playing = true;
            scheduleTrainLoop();
          }
        }
        postTelemetry();
        if (msg.resample) await emitProbeAndSample(true);
        break;
      }

      case "sample-probe": {
        if (typeof msg.probeText === "string") state.probeText = msg.probeText;
        if (typeof msg.temperature === "number") state.temperature = msg.temperature;
        if (typeof msg.sampleSeed === "number") state.sampleSeed = msg.sampleSeed >>> 0;
        await emitProbeAndSample(Boolean(msg.stream));
        break;
      }

      default:
        break;
    }
  } catch (err) {
    post("error", { message: err?.message || String(err) });
  }
};
