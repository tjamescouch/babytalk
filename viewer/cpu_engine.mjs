// Pure typed-array Float32 / Float64 forward, symbolic reverse-mode VJP, attention probe,
// and bias-corrected Adam engine for `mumble`, `parrot`, and `talk`.
// Matches `src/models/{mumble,parrot,talk}.sel` and `synth/export.py` to < 1e-4 nats/char in f32
// and < 1e-12 in f64.

export const V = 65;
export const L = 16;
export const DM = 64;
export const DK = 32;
export const DH = 128;
export const BATCH = 64;
export const LN_EPS = 1e-5;
export const INV_SQRT_DK = 1.0 / Math.sqrt(32.0);

export const TALK_LAYOUT = [
  { name: "Em", offset: 0, length: 4160, rows: 65, cols: 64 },
  { name: "P", offset: 4160, length: 1024, rows: 16, cols: 64 },
  { name: "Wq", offset: 5184, length: 2048, rows: 32, cols: 64 },
  { name: "Wk", offset: 7232, length: 2048, rows: 32, cols: 64 },
  { name: "Wv", offset: 9280, length: 4096, rows: 64, cols: 64 },
  { name: "W1", offset: 13376, length: 8192, rows: 128, cols: 64 },
  { name: "b1", offset: 21568, length: 128, rows: 128, cols: 1 },
  { name: "W2", offset: 21696, length: 8192, rows: 64, cols: 128 },
  { name: "b2", offset: 29888, length: 64, rows: 64, cols: 1 },
  { name: "Wo", offset: 29952, length: 4160, rows: 65, cols: 64 },
];

export const TALK_NUM_PARAMS = 34112;

export function tokenizeCorpus(rawText) {
  const charSet = new Set();
  for (let i = 0; i < rawText.length; i++) charSet.add(rawText[i]);
  const vocab = Array.from(charSet).sort();
  const stoi = new Map();
  vocab.forEach((ch, idx) => stoi.set(ch, idx));
  const tokens = new Uint8Array(rawText.length);
  for (let i = 0; i < rawText.length; i++) tokens[i] = stoi.get(rawText[i]);
  const nWin = tokens.length - L;
  const cut = Math.floor(nWin * 0.9); // exact match to sel's train(windows(C, 16), 0.9) = 229,854
  return { vocab, stoi, tokens, nWin, cut, dtrCount: cut, dteCount: nWin - cut };
}

export class Mulberry32 {
  constructor(seed = 0xACE1) {
    this.state = seed >>> 0;
  }
  nextU32() {
    let t = (this.state += 0x6D2B79F5) >>> 0;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  }
  nextFloat() {
    return this.nextU32() / 4294967296.0;
  }
  nextInt(maxExclusive) {
    return Math.floor(this.nextFloat() * maxExclusive);
  }
  nextGaussian() {
    const u1 = Math.max(1e-12, this.nextFloat());
    const u2 = this.nextFloat();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }
}

export function initParams(rung, seed = 42) {
  const rng = new Mulberry32(seed);
  if (rung === "mumble") {
    return new Float32Array(V);
  }
  if (rung === "parrot") {
    const out = new Float32Array(V * V);
    const scale = 0.02;
    for (let i = 0; i < out.length; i++) out[i] = rng.nextGaussian() * scale;
    return out;
  }
  // talk: Glorot / normal(0, 0.08 / sqrt(fan_in)) matching sel & init_student so step 0 starts at ~4.17 nats/char
  const out = new Float32Array(TALK_NUM_PARAMS);
  for (const spec of TALK_LAYOUT) {
    if (spec.cols === 1) {
      out.fill(0.0, spec.offset, spec.offset + spec.length);
    } else {
      const std = spec.name === "Em" || spec.name === "P"
        ? 0.08
        : spec.name === "W1"
          ? Math.sqrt(2.0 / spec.cols) * 0.25
          : 0.08 / Math.sqrt(spec.cols);
      for (let i = 0; i < spec.length; i++) {
        out[spec.offset + i] = rng.nextGaussian() * std;
      }
    }
  }
  return out;
}

export function fillBatchBuffers(tokens, starts, xbF32, ybF32) {
  const bsz = starts.length;
  let k = 0;
  for (let b = 0; b < bsz; b++) {
    const s = starts[b];
    for (let i = 0; i < L; i++, k++) {
      xbF32[k] = tokens[s + i];
      ybF32[k] = tokens[s + i + 1];
    }
  }
}

// ---------------- mumble CPU forward + VJP ----------------

export function mumbleLossAndGrad(theta, yb, bsz, gradOut = null) {
  let mx = theta[0];
  for (let v = 1; v < V; v++) if (theta[v] > mx) mx = theta[v];
  let sumExp = 0.0;
  const probs = new Float64Array(V);
  for (let v = 0; v < V; v++) {
    const e = Math.exp(theta[v] - mx);
    probs[v] = e;
    sumExp += e;
  }
  const lse = mx + Math.log(sumExp);
  for (let v = 0; v < V; v++) probs[v] /= sumExp;

  const total = bsz * L;
  let nll = 0.0;
  if (gradOut) {
    for (let v = 0; v < V; v++) gradOut[v] = probs[v];
  }
  const invTotal = 1.0 / total;
  for (let idx = 0; idx < total; idx++) {
    const y = yb[idx] | 0;
    nll += lse - theta[y];
    if (gradOut) gradOut[y] -= invTotal;
  }
  return nll * invTotal;
}

// ---------------- parrot CPU forward + VJP ----------------

export function parrotLossAndGrad(theta, xb, yb, bsz, gradOut = null) {
  if (gradOut) gradOut.fill(0.0);
  const probsRow = new Float64Array(V * V);
  const lseRow = new Float64Array(V);
  for (let r = 0; r < V; r++) {
    const base = r * V;
    let mx = theta[base];
    for (let c = 1; c < V; c++) if (theta[base + c] > mx) mx = theta[base + c];
    let s = 0.0;
    for (let c = 0; c < V; c++) {
      const e = Math.exp(theta[base + c] - mx);
      probsRow[base + c] = e;
      s += e;
    }
    lseRow[r] = mx + Math.log(s);
    const invS = 1.0 / s;
    for (let c = 0; c < V; c++) probsRow[base + c] *= invS;
  }

  const total = bsz * L;
  const invTotal = 1.0 / total;
  let nll = 0.0;
  for (let idx = 0; idx < total; idx++) {
    const x = xb[idx] | 0;
    const y = yb[idx] | 0;
    const base = x * V;
    nll += lseRow[x] - theta[base + y];
    if (gradOut) {
      for (let c = 0; c < V; c++) gradOut[base + c] += probsRow[base + c] * invTotal;
      gradOut[base + y] -= invTotal;
    }
  }
  return nll * invTotal;
}

// ---------------- talk CPU forward + VJP + attention probe ----------------

export function talkProbeSingle(theta, xTokens) {
  // Single 16-char window -> { attn: Float32Array(256), scores: Float32Array(256), logits: Float32Array(16*65), probsLast: Float32Array(65) }
  const EmOff = 0, POff = 4160, WqOff = 5184, WkOff = 7232, WvOff = 9280;
  const W1Off = 13376, b1Off = 21568, W2Off = 21696, b2Off = 29888, WoOff = 29952;

  const h0 = new Float64Array(L * DM);
  for (let i = 0; i < L; i++) {
    const tok = xTokens[i] | 0;
    for (let d = 0; d < DM; d++) {
      h0[i * DM + d] = theta[EmOff + tok * DM + d] + theta[POff + i * DM + d];
    }
  }

  const q = new Float64Array(L * DK);
  const k = new Float64Array(L * DK);
  const v = new Float64Array(L * DM);
  for (let i = 0; i < L; i++) {
    const hBase = i * DM;
    for (let r = 0; r < DK; r++) {
      let sq = 0.0, sk = 0.0;
      const wqBase = WqOff + r * DM;
      const wkBase = WkOff + r * DM;
      for (let d = 0; d < DM; d++) {
        const hv = h0[hBase + d];
        sq += theta[wqBase + d] * hv;
        sk += theta[wkBase + d] * hv;
      }
      q[i * DK + r] = sq;
      k[i * DK + r] = sk;
    }
    for (let r = 0; r < DM; r++) {
      let sv = 0.0;
      const wvBase = WvOff + r * DM;
      for (let d = 0; d < DM; d++) sv += theta[wvBase + d] * h0[hBase + d];
      v[i * DM + r] = sv;
    }
  }

  const attn = new Float32Array(L * L);
  const scores = new Float32Array(L * L);
  const h1 = new Float64Array(L * DM);
  const rowExp = new Float64Array(L);

  for (let i = 0; i < L; i++) {
    let mx = -Infinity;
    for (let j = 0; j < L; j++) {
      let dot = 0.0;
      for (let r = 0; r < DK; r++) dot += q[i * DK + r] * k[j * DK + r];
      const sc = dot * INV_SQRT_DK;
      scores[i * L + j] = sc;
      const masked = j > i ? sc - 1e9 * INV_SQRT_DK : sc;
      rowExp[j] = masked;
      if (masked > mx) mx = masked;
    }
    let sum = 0.0;
    for (let j = 0; j < L; j++) {
      const e = j > i ? 0.0 : Math.exp(rowExp[j] - mx);
      rowExp[j] = e;
      sum += e;
    }
    const invSum = 1.0 / sum;
    for (let j = 0; j < L; j++) {
      attn[i * L + j] = rowExp[j] * invSum;
    }
    for (let d = 0; d < DM; d++) {
      let ctx = 0.0;
      for (let j = 0; j <= i; j++) ctx += (rowExp[j] * invSum) * v[j * DM + d];
      h1[i * DM + d] = h0[i * DM + d] + ctx;
    }
  }

  const h2 = new Float64Array(L * DM);
  const act = new Float64Array(DH);
  for (let i = 0; i < L; i++) {
    const hBase = i * DM;
    for (let h = 0; h < DH; h++) {
      let s = theta[b1Off + h];
      const w1Base = W1Off + h * DM;
      for (let d = 0; d < DM; d++) s += theta[w1Base + d] * h1[hBase + d];
      act[h] = s > 0.0 ? s : 0.0;
    }
    for (let d = 0; d < DM; d++) {
      let s = h1[hBase + d] + theta[b2Off + d];
      const w2Base = W2Off + d * DH;
      for (let h = 0; h < DH; h++) s += theta[w2Base + h] * act[h];
      h2[hBase + d] = s;
    }
  }

  const logits = new Float32Array(L * V);
  const norm = new Float64Array(DM);
  for (let i = 0; i < L; i++) {
    const hBase = i * DM;
    let mu = 0.0;
    for (let d = 0; d < DM; d++) mu += h2[hBase + d];
    mu /= DM;
    let vr = 0.0;
    for (let d = 0; d < DM; d++) {
      const c = h2[hBase + d] - mu;
      norm[d] = c;
      vr += c * c;
    }
    const rstd = 1.0 / Math.sqrt(vr / DM + LN_EPS);
    for (let d = 0; d < DM; d++) norm[d] *= rstd;
    for (let c = 0; c < V; c++) {
      let s = 0.0;
      const woBase = WoOff + c * DM;
      for (let d = 0; d < DM; d++) s += theta[woBase + d] * norm[d];
      logits[i * V + c] = s;
    }
  }

  const probsLast = new Float32Array(V);
  const lastBase = (L - 1) * V;
  let mxL = logits[lastBase];
  for (let c = 1; c < V; c++) if (logits[lastBase + c] > mxL) mxL = logits[lastBase + c];
  let sumL = 0.0;
  for (let c = 0; c < V; c++) {
    const e = Math.exp(logits[lastBase + c] - mxL);
    probsLast[c] = e;
    sumL += e;
  }
  for (let c = 0; c < V; c++) probsLast[c] /= sumL;

  return { attn, scores, logits, probsLast };
}

export function talkLossAndGrad(theta, xb, yb, bsz, gradOut = null) {
  const EmOff = 0, POff = 4160, WqOff = 5184, WkOff = 7232, WvOff = 9280;
  const W1Off = 13376, b1Off = 21568, W2Off = 21696, b2Off = 29888, WoOff = 29952;

  const BL = bsz * L;
  const h0 = new Float64Array(BL * DM);
  const q = new Float64Array(BL * DK);
  const k = new Float64Array(BL * DK);
  const vp = new Float64Array(BL * DM);
  const att = new Float64Array(bsz * L * L);
  const h1 = new Float64Array(BL * DM);
  const pre = new Float64Array(BL * DH);
  const act = new Float64Array(BL * DH);
  const h2 = new Float64Array(BL * DM);
  const nrm = new Float64Array(BL * DM);
  const rstdArr = new Float64Array(BL);
  const logits = new Float64Array(V);
  const dlogitsAll = gradOut ? new Float64Array(BL * V) : null;

  let totalNll = 0.0;
  const invBL = 1.0 / BL;

  for (let b = 0; b < bsz; b++) {
    const bL = b * L;
    // 1. Embed + Posenc & Q, K, V projections
    for (let i = 0; i < L; i++) {
      const bi = bL + i;
      const tok = xb[bi] | 0;
      const hBase = bi * DM;
      const emBase = EmOff + tok * DM;
      const pBase = POff + i * DM;
      for (let d = 0; d < DM; d++) {
        h0[hBase + d] = theta[emBase + d] + theta[pBase + d];
      }
      for (let r = 0; r < DK; r++) {
        let sq = 0.0, sk = 0.0;
        const wqB = WqOff + r * DM;
        const wkB = WkOff + r * DM;
        for (let d = 0; d < DM; d++) {
          const hv = h0[hBase + d];
          sq += theta[wqB + d] * hv;
          sk += theta[wkB + d] * hv;
        }
        q[bi * DK + r] = sq;
        k[bi * DK + r] = sk;
      }
      for (let r = 0; r < DM; r++) {
        let sv = 0.0;
        const wvB = WvOff + r * DM;
        for (let d = 0; d < DM; d++) sv += theta[wvB + d] * h0[hBase + d];
        vp[hBase + r] = sv;
      }
    }

    // 2. Causal soft-selection attention
    const attBaseB = b * L * L;
    for (let i = 0; i < L; i++) {
      const qiBase = (bL + i) * DK;
      let mx = -Infinity;
      for (let j = 0; j < L; j++) {
        let dot = 0.0;
        const kjBase = (bL + j) * DK;
        for (let r = 0; r < DK; r++) dot += q[qiBase + r] * k[kjBase + r];
        const sc = (j > i ? dot - 1e9 : dot) * INV_SQRT_DK;
        att[attBaseB + i * L + j] = sc;
        if (sc > mx) mx = sc;
      }
      let s = 0.0;
      for (let j = 0; j < L; j++) {
        const e = Math.exp(att[attBaseB + i * L + j] - mx);
        att[attBaseB + i * L + j] = e;
        s += e;
      }
      const invS = 1.0 / s;
      for (let j = 0; j < L; j++) att[attBaseB + i * L + j] *= invS;

      const h1Base = (bL + i) * DM;
      const h0Base = h1Base;
      for (let d = 0; d < DM; d++) {
        let ctx = 0.0;
        for (let j = 0; j < L; j++) {
          ctx += att[attBaseB + i * L + j] * vp[(bL + j) * DM + d];
        }
        h1[h1Base + d] = h0[h0Base + d] + ctx;
      }
    }

    // 3. FFN + LayerNorm + Output Head + Xent
    for (let i = 0; i < L; i++) {
      const bi = bL + i;
      const h1B = bi * DM;
      const preB = bi * DH;
      for (let h = 0; h < DH; h++) {
        let s = theta[b1Off + h];
        const w1B = W1Off + h * DM;
        for (let d = 0; d < DM; d++) s += theta[w1B + d] * h1[h1B + d];
        pre[preB + h] = s;
        act[preB + h] = s > 0.0 ? s : 0.0;
      }
      let mu = 0.0;
      for (let d = 0; d < DM; d++) {
        let s = h1[h1B + d] + theta[b2Off + d];
        const w2B = W2Off + d * DH;
        for (let h = 0; h < DH; h++) s += theta[w2B + h] * act[preB + h];
        h2[h1B + d] = s;
        mu += s;
      }
      mu /= DM;
      let vr = 0.0;
      for (let d = 0; d < DM; d++) {
        const c = h2[h1B + d] - mu;
        nrm[h1B + d] = c;
        vr += c * c;
      }
      const rstd = 1.0 / Math.sqrt(vr / DM + LN_EPS);
      rstdArr[bi] = rstd;
      for (let d = 0; d < DM; d++) nrm[h1B + d] *= rstd;

      let mxLogit = -Infinity;
      for (let c = 0; c < V; c++) {
        let s = 0.0;
        const woB = WoOff + c * DM;
        for (let d = 0; d < DM; d++) s += theta[woB + d] * nrm[h1B + d];
        logits[c] = s;
        if (s > mxLogit) mxLogit = s;
      }
      let sumExp = 0.0;
      for (let c = 0; c < V; c++) sumExp += Math.exp(logits[c] - mxLogit);
      const lse = mxLogit + Math.log(sumExp);
      const yTarget = yb[bi] | 0;
      totalNll += lse - logits[yTarget];

      if (dlogitsAll) {
        const dlB = bi * V;
        const invSum = 1.0 / sumExp;
        for (let c = 0; c < V; c++) {
          dlogitsAll[dlB + c] = Math.exp(logits[c] - mxLogit) * invSum * invBL;
        }
        dlogitsAll[dlB + yTarget] -= invBL;
      }
    }
  }

  const loss = totalNll * invBL;
  if (!gradOut) return loss;

  const g = new Float64Array(TALK_NUM_PARAMS);
  const dn = new Float64Array(DM);
  const dh2 = new Float64Array(BL * DM);
  const dpre = new Float64Array(DH);
  const dh1 = new Float64Array(BL * DM);
  const dvp = new Float64Array(L * DM);
  const datt = new Float64Array(L * L);
  const dsc = new Float64Array(L * L);
  const dq = new Float64Array(L * DK);
  const dk = new Float64Array(L * DK);
  const dh0 = new Float64Array(DM);

  // Backward: Out + LayerNorm + FFN
  for (let bi = 0; bi < BL; bi++) {
    const dlB = bi * V;
    const hB = bi * DM;
    const preB = bi * DH;

    dn.fill(0.0);
    for (let c = 0; c < V; c++) {
      const dl = dlogitsAll[dlB + c];
      const woB = WoOff + c * DM;
      for (let d = 0; d < DM; d++) {
        g[woB + d] += dl * nrm[hB + d];
        dn[d] += dl * theta[woB + d];
      }
    }

    let meanDn = 0.0, meanDnY = 0.0;
    for (let d = 0; d < DM; d++) {
      meanDn += dn[d];
      meanDnY += dn[d] * nrm[hB + d];
    }
    meanDn /= DM;
    meanDnY /= DM;
    const rstd = rstdArr[bi];
    for (let d = 0; d < DM; d++) {
      const v = rstd * (dn[d] - meanDn - nrm[hB + d] * meanDnY);
      dh2[hB + d] = v;
      g[b2Off + d] += v;
    }

    dpre.fill(0.0);
    for (let d = 0; d < DM; d++) {
      const dh2v = dh2[hB + d];
      const w2B = W2Off + d * DH;
      for (let h = 0; h < DH; h++) {
        g[w2B + h] += dh2v * act[preB + h];
        dpre[h] += dh2v * theta[w2B + h];
      }
    }
    for (let h = 0; h < DH; h++) {
      if (pre[preB + h] <= 0.0) dpre[h] = 0.0;
      g[b1Off + h] += dpre[h];
    }
    for (let d = 0; d < DM; d++) dh1[hB + d] = dh2[hB + d];
    for (let h = 0; h < DH; h++) {
      const dp = dpre[h];
      if (dp === 0.0) continue;
      const w1B = W1Off + h * DM;
      for (let d = 0; d < DM; d++) {
        g[w1B + d] += dp * h1[hB + d];
        dh1[hB + d] += dp * theta[w1B + d];
      }
    }
  }

  // Backward: Causal soft-selection attention + Embed/Posenc
  for (let b = 0; b < bsz; b++) {
    const bL = b * L;
    const attB = b * L * L;
    dvp.fill(0.0);
    dq.fill(0.0);
    dk.fill(0.0);

    for (let i = 0; i < L; i++) {
      const dh1B = (bL + i) * DM;
      let sumA = 0.0;
      for (let j = 0; j < L; j++) {
        let da = 0.0;
        const vpB = (bL + j) * DM;
        const aij = att[attB + i * L + j];
        for (let d = 0; d < DM; d++) {
          const dhv = dh1[dh1B + d];
          da += dhv * vp[vpB + d];
          dvp[j * DM + d] += aij * dhv;
        }
        datt[i * L + j] = da;
        sumA += da * aij;
      }
      for (let j = 0; j < L; j++) {
        dsc[i * L + j] = att[attB + i * L + j] * (datt[i * L + j] - sumA) * INV_SQRT_DK;
      }
    }

    for (let i = 0; i < L; i++) {
      for (let j = 0; j < L; j++) {
        const ds = dsc[i * L + j];
        if (ds === 0.0) continue;
        const kjB = (bL + j) * DK;
        const qiB = (bL + i) * DK;
        for (let r = 0; r < DK; r++) {
          dq[i * DK + r] += ds * k[kjB + r];
          dk[j * DK + r] += ds * q[qiB + r];
        }
      }
    }

    for (let i = 0; i < L; i++) {
      const bi = bL + i;
      const h0B = bi * DM;
      for (let d = 0; d < DM; d++) dh0[d] = dh1[h0B + d];

      for (let r = 0; r < DK; r++) {
        const dqv = dq[i * DK + r];
        const dkv = dk[i * DK + r];
        const wqB = WqOff + r * DM;
        const wkB = WkOff + r * DM;
        for (let d = 0; d < DM; d++) {
          const hv = h0[h0B + d];
          g[wqB + d] += dqv * hv;
          g[wkB + d] += dkv * hv;
          dh0[d] += dqv * theta[wqB + d] + dkv * theta[wkB + d];
        }
      }
      for (let r = 0; r < DM; r++) {
        const dvv = dvp[i * DM + r];
        const wvB = WvOff + r * DM;
        for (let d = 0; d < DM; d++) {
          g[wvB + d] += dvv * h0[h0B + d];
          dh0[d] += dvv * theta[wvB + d];
        }
      }

      const tok = xb[bi] | 0;
      const emB = EmOff + tok * DM;
      const pB = POff + i * DM;
      for (let d = 0; d < DM; d++) {
        g[pB + d] += dh0[d];
        g[emB + d] += dh0[d];
      }
    }
  }

  for (let i = 0; i < TALK_NUM_PARAMS; i++) gradOut[i] = g[i];
  return loss;
}

export function adamStepCpu(theta, grad, m, v, step1Based, lr) {
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const bc1 = 1.0 - Math.pow(b1, step1Based);
  const bc2 = 1.0 - Math.pow(b2, step1Based);
  for (let i = 0; i < theta.length; i++) {
    const gi = grad[i];
    const mi = b1 * m[i] + (1.0 - b1) * gi;
    const vi = b2 * v[i] + (1.0 - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    const mHat = mi / bc1;
    const vHat = vi / bc2;
    theta[i] -= lr * mHat / (Math.sqrt(vHat) + eps);
  }
}

export function sampleNextChar(probs, temperature, rng, logitsOpt = null) {
  if (temperature <= 0.02) {
    let best = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
    return best;
  }
  const scaled = new Float64Array(V);
  if (logitsOpt) {
    let mx = -Infinity;
    for (let i = 0; i < V; i++) {
      const v = logitsOpt[i] / temperature;
      scaled[i] = v;
      if (v > mx) mx = v;
    }
    let s = 0.0;
    for (let i = 0; i < V; i++) {
      scaled[i] = Math.exp(scaled[i] - mx);
      s += scaled[i];
    }
    for (let i = 0; i < V; i++) scaled[i] /= s;
  } else {
    let s = 0.0;
    const invT = 1.0 / temperature;
    for (let i = 0; i < V; i++) {
      const p = Math.pow(Math.max(1e-12, probs[i]), invT);
      scaled[i] = p;
      s += p;
    }
    for (let i = 0; i < V; i++) scaled[i] /= s;
  }
  const u = rng.nextFloat();
  let cum = 0.0;
  for (let i = 0; i < V; i++) {
    cum += scaled[i];
    if (u <= cum) return i;
  }
  return V - 1;
}
