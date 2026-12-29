// Zero-backend monochrome phosphor browser workbench (`owl/components/babytalk-workbench.md`).
// Renders verbatim `.sel` source with synchronized block highlighting, real-time phosphor loss scope,
// 16x16 causal soft-selection heatmap (or 65x65 parrot transition matrix), next-char belief bars,
// and live token-by-token story sampling driven by `worker.mjs`.

import { SEL_SOURCES } from "./sel_sources.mjs";
import { CHECKPOINT_META } from "./checkpoints.mjs";

const ui = {
  rung: "talk",
  playing: false,
  step: 4000,
  unit: "nats", // "nats" | "bits"
  backend: "webgpu",
  adapterLabel: "WebGPU",
  vocab: CHECKPOINT_META.vocab,
  dtrHistory: [],
  dteHistory: [],
  dtrLoss: null,
  dteLoss: null,
  stepsPerSec: 0,
  probeFrame: null, // latest probe-frame payload
  highlightGroup: null, // "embed" | "posenc" | "attn" | "ffn" | "out" | "objective" | null
  evolutionSnapshots: new Map(), // stepKey -> { rung, step, text, loss }
  hoverAttnCell: null, // { r, c }
  hoverLossX: null,
};

const els = {
  rungBtns: Array.from(document.querySelectorAll("header [data-rung]")),
  trainBtn: document.getElementById("trainBtn"),
  fromZeroBtn: document.getElementById("fromZeroBtn"),
  stepBtn: document.getElementById("stepBtn"),
  scrubSlider: document.getElementById("scrubSlider"),
  stepReadout: document.getElementById("stepReadout"),
  rateBadge: document.getElementById("rateBadge"),
  backendBadge: document.getElementById("backendBadge"),
  settingsBtn: document.getElementById("settingsBtn"),
  settingsPopover: document.getElementById("settingsPopover"),
  backendSelect: document.getElementById("backendSelect"),
  lrSelect: document.getElementById("lrSelect"),
  unitSelect: document.getElementById("unitSelect"),
  seedSelect: document.getElementById("seedSelect"),
  activeFileLabel: document.getElementById("activeFileLabel"),
  selCodeWrap: document.getElementById("selCodeWrap"),
  gapContext: document.getElementById("gapContext"),
  gapAttn: document.getElementById("gapAttn"),
  lossCanvas: document.getElementById("lossCanvas"),
  lossReadout: document.getElementById("lossReadout"),
  lossTooltip: document.getElementById("lossTooltip"),
  matrixTitle: document.getElementById("matrixTitle"),
  matrixSub: document.getElementById("matrixSub"),
  probeInput: document.getElementById("probeInput"),
  presetPrompt: document.getElementById("presetPrompt"),
  probeWarn: document.getElementById("probeWarn"),
  attnCanvas: document.getElementById("attnCanvas"),
  attnTooltip: document.getElementById("attnTooltip"),
  beliefHdr: document.getElementById("beliefHdr"),
  beliefBars: document.getElementById("beliefBars"),
  resampleBtn: document.getElementById("resampleBtn"),
  tempSlider: document.getElementById("tempSlider"),
  tempReadout: document.getElementById("tempReadout"),
  sampleMeta: document.getElementById("sampleMeta"),
  storyStream: document.getElementById("storyStream"),
  evoList: document.getElementById("evoList"),
  footerStatus: document.getElementById("footerStatus"),
  srLive: document.getElementById("srLive"),
};

function fmtChar(ch) {
  if (ch === " ") return "␣";
  if (ch === "\n") return "↵";
  return ch;
}

function toUnit(natsVal) {
  if (natsVal == null || Number.isNaN(natsVal)) return null;
  return ui.unit === "bits" ? natsVal / Math.LN2 : natsVal;
}

function unitLabel() {
  return ui.unit === "bits" ? "bits/char" : "nats/char";
}

function classifySelLine(line) {
  const s = line.trim();
  if (s.startsWith("embed(")) return "embed";
  if (s.startsWith("posenc(")) return "posenc";
  if (s.startsWith("attn(") || s.startsWith("where y[i]") || s.startsWith("attn_map") || s.startsWith("where A[i, j]") || s.startsWith("M[i, j]") || s.startsWith("pos =")) return "attn";
  if (s.startsWith("ffn(")) return "ffn";
  if (s.startsWith("out(")) return "out";
  if (s.includes("= @") || s.includes(" via ") || s.includes("_heldout") || s.startsWith("net =")) return "objective";
  return null;
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function formatSelSyntax(line) {
  if (line.trim().startsWith("--")) {
    return `<span class="cm">${escapeHtml(line)}</span>`;
  }
  const escaped = escapeHtml(line);
  return escaped.replace(/(@|%\[[^\]]+\]|&gt;&gt;|\\xs\.|\\x\.|\bwhere\b|\bvia\b|\bxent\b)/g, '<span class="op">$1</span>');
}

function renderSelSource() {
  const modelKey = ui.rung === "taught" ? "talk" : ui.rung;
  els.activeFileLabel.textContent =
    ui.rung === "taught"
      ? "src/models/talk.sel (distilled taught Q5.11 weights)"
      : `src/models/${modelKey}.sel`;

  const blocks = [
    { hdr: "src/corpus.sel", src: SEL_SOURCES.corpus },
    { hdr: `src/models/${modelKey}.sel`, src: SEL_SOURCES[modelKey] },
    { hdr: "src/ladder.sel", src: SEL_SOURCES.ladder },
  ];

  const html = [];
  for (const b of blocks) {
    html.push(`<div class="code-file-hdr">${escapeHtml(b.hdr)}</div>`);
    const lines = b.src.replace(/\n$/, "").split("\n");
    lines.forEach((line, idx) => {
      const grp = classifySelLine(line);
      const grpAttr = grp ? ` data-block="${grp}"` : "";
      const hlCls = grp && ui.highlightGroup === grp ? " hl" : "";
      html.push(
        `<div class="sel-line${hlCls}"${grpAttr}><span class="ln">${idx + 1}</span><span>${formatSelSyntax(line)}</span></div>`
      );
    });
  }
  els.selCodeWrap.innerHTML = html.join("");

  els.selCodeWrap.querySelectorAll(".sel-line[data-block]").forEach((row) => {
    row.addEventListener("mouseenter", () => setHighlightGroup(row.dataset.block));
    row.addEventListener("mouseleave", () => setHighlightGroup(null));
  });
}

function setHighlightGroup(grp) {
  ui.highlightGroup = grp;
  els.selCodeWrap.querySelectorAll(".sel-line[data-block]").forEach((row) => {
    row.classList.toggle("hl", row.dataset.block === grp);
  });
  document.getElementById("scopePanel").style.borderColor = grp === "objective" ? "#fff" : "";
  document.getElementById("attnStage").style.borderColor =
    grp === "attn" || grp === "embed" || grp === "posenc" ? "#fff" : "";
  document.getElementById("beliefWrap").style.borderColor =
    grp === "out" || grp === "ffn" ? "#fff" : "";
}

function updateLadderTable() {
  const r = CHECKPOINT_META.rungs;
  document.getElementById("ref-mumble").textContent = toUnit(r.mumble.dte_nats).toFixed(3);
  document.getElementById("ref-parrot").textContent = toUnit(r.parrot.dte_nats).toFixed(3);
  document.getElementById("ref-talk").textContent = toUnit(r.talk.dte_nats).toFixed(3);
  document.getElementById("ref-taught").textContent = toUnit(r.taught.dte_nats).toFixed(3);

  for (const name of ["mumble", "parrot", "talk", "taught"]) {
    const tr = document.getElementById(`row-${name}`);
    const tdCur = document.getElementById(`cur-${name}`);
    const isAct = ui.rung === name;
    tr.dataset.active = isAct ? "true" : "false";
    if (isAct && ui.dteLoss != null) {
      tdCur.textContent = toUnit(ui.dteLoss).toFixed(3);
    } else {
      tdCur.textContent = "—";
    }
  }

  const mumbleN = r.mumble.dte_nats;
  const parrotN = r.parrot.dte_nats;
  const activeDte = ui.dteLoss ?? ui.dtrLoss ?? r[ui.rung]?.dte_nats ?? 4.174;
  const ctxGap = toUnit(mumbleN - parrotN);
  const attnGap = toUnit(parrotN - activeDte);

  els.gapContext.textContent = `context_helps: ${ctxGap >= 0 ? "+" : ""}${ctxGap.toFixed(3)}`;
  els.gapContext.classList.toggle("pos", ctxGap > 0);

  els.gapAttn.textContent = `attention_helps: ${attnGap >= 0 ? "+" : ""}${attnGap.toFixed(3)}`;
  els.gapAttn.classList.toggle("pos", attnGap > 0);
}

function syncCanvasDpr(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(10, Math.floor(rect.width * dpr));
  const h = Math.max(10, Math.floor(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return { ctx: canvas.getContext("2d"), w, h, dpr, cssW: rect.width, cssH: rect.height };
}

// ---------------- Phosphor Loss Oscilloscope ----------------

function drawLossScope() {
  const { ctx, w, h, dpr } = syncCanvasDpr(els.lossCanvas);
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, w, h);

  const padL = 46 * dpr;
  const padR = 86 * dpr;
  const padT = 14 * dpr;
  const padB = 22 * dpr;
  const pw = Math.max(10, w - padL - padR);
  const ph = Math.max(10, h - padT - padB);

  const maxStep = Math.max(
    ui.rung === "mumble" ? 300 : ui.rung === "parrot" ? 600 : 4000,
    ui.step,
    100
  );
  const yMinNats = 1.25;
  const yMaxNats = 4.60;
  const yMin = toUnit(yMinNats);
  const yMax = toUnit(yMaxNats);

  const xOf = (st) => padL + (Math.min(maxStep, Math.max(0, st)) / maxStep) * pw;
  const yOf = (val) => padT + (1.0 - (val - yMin) / (yMax - yMin)) * ph;

  // Phosphor graticule grid
  ctx.strokeStyle = "#16161a";
  ctx.lineWidth = 1 * dpr;
  ctx.font = `${10 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.fillStyle = "#6e6e77";

  const yTicks = ui.unit === "bits" ? [2.0, 3.0, 4.0, 5.0, 6.0] : [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];
  for (const tv of yTicks) {
    if (tv < yMin || tv > yMax) continue;
    const y = yOf(tv);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(tv.toFixed(1), padL - 6 * dpr, y);
  }

  const xTicks = [0, 0.25, 0.5, 0.75, 1.0].map((f) => Math.round(f * maxStep));
  for (const st of xTicks) {
    const x = xOf(st);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + ph);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(st.toLocaleString(), x, padT + ph + 5 * dpr);
  }

  // Horizontal ladder reference markers
  const refs = [
    { label: "uniform", val: toUnit(Math.log(65)), dash: [2 * dpr, 4 * dpr], col: "#45454d" },
    { label: "mumble", val: toUnit(CHECKPOINT_META.rungs.mumble.dte_nats), dash: [4 * dpr, 4 * dpr], col: "#7a7a85" },
    { label: "parrot", val: toUnit(CHECKPOINT_META.rungs.parrot.dte_nats), dash: [4 * dpr, 3 * dpr], col: "#a4a4b0" },
    { label: "talk", val: toUnit(CHECKPOINT_META.rungs.talk.dte_nats), dash: [2 * dpr, 2 * dpr], col: "#d4d4dc" },
    { label: "taught", val: toUnit(CHECKPOINT_META.rungs.taught.dte_nats), dash: [1 * dpr, 2 * dpr], col: "#ffffff" },
  ];

  for (const rf of refs) {
    const y = yOf(rf.val);
    if (y < padT || y > padT + ph) continue;
    ctx.save();
    ctx.strokeStyle = rf.col;
    ctx.setLineDash(rf.dash);
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = rf.col;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(`${rf.label} ${rf.val.toFixed(2)}`, padL + pw + 5 * dpr, y);
  }

  // Background reference curve of talk's 0..4000 milestone envelope (dim phosphor guide)
  if (ui.rung === "talk" || ui.rung === "taught") {
    const ms = CHECKPOINT_META.rungs.talk.milestones;
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.18)";
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath();
    ms.forEach((p, idx) => {
      const x = xOf(p.step);
      const y = yOf(toUnit(p.dte_nats));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  }

  // Live Dtr trace (thin grey-white phosphor)
  if (ui.dtrHistory.length > 0) {
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.52)";
    ctx.lineWidth = 1.25 * dpr;
    ctx.beginPath();
    ui.dtrHistory.forEach((pt, idx) => {
      const x = xOf(pt.step);
      const y = Math.max(padT, Math.min(padT + ph, yOf(toUnit(pt.loss))));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  }

  // Live Dte held-out trace (crisp high-intensity #fff phosphor beam)
  if (ui.dteHistory.length > 0) {
    ctx.save();
    ctx.shadowColor = "rgba(255,255,255,0.65)";
    ctx.shadowBlur = 6 * dpr;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.0 * dpr;
    ctx.beginPath();
    ui.dteHistory.forEach((pt, idx) => {
      const x = xOf(pt.step);
      const y = Math.max(padT, Math.min(padT + ph, yOf(toUnit(pt.loss))));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    const last = ui.dteHistory[ui.dteHistory.length - 1];
    const lx = xOf(last.step);
    const ly = Math.max(padT, Math.min(padT + ph, yOf(toUnit(last.loss))));
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(lx, ly, 3.2 * dpr, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  const dtrTxt = ui.dtrLoss != null ? toUnit(ui.dtrLoss).toFixed(3) : "—";
  const dteTxt = ui.dteLoss != null ? toUnit(ui.dteLoss).toFixed(3) : "—";
  els.lossReadout.textContent = `${ui.rung} · step ${ui.step.toLocaleString()}\nDtr ${dtrTxt} · Dte ${dteTxt} ${unitLabel()}`;
}

// ---------------- 16x16 Causal Soft-Selection Matrix (and 65x65 Parrot Matrix) ----------------

function drawAttentionMatrix() {
  const { ctx, w, h, dpr } = syncCanvasDpr(els.attnCanvas);
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, w, h);

  const pf = ui.probeFrame;
  if (!pf) return;

  if (pf.rung === "parrot" && pf.parrotMatrix) {
    els.matrixTitle.innerHTML = `BIGRAM TRANSITION TABLE · <b>softmax(B[x_i])</b>`;
    els.matrixSub.textContent = "65 × 65 · PARROT";
    const pad = 16 * dpr;
    const side = Math.max(20, Math.min(w - pad * 2, h - pad * 2));
    const ox = Math.floor((w - side) / 2);
    const oy = Math.floor((h - side) / 2);
    const cell = side / 65;

    for (let r = 0; r < 65; r++) {
      for (let c = 0; c < 65; c++) {
        const p = pf.parrotMatrix[r * 65 + c];
        const lum = Math.min(255, Math.floor(Math.pow(Math.min(1, p * 3.2), 0.62) * 255));
        if (lum > 1) {
          ctx.fillStyle = `rgb(${lum},${lum},${lum})`;
          ctx.fillRect(ox + c * cell, oy + r * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
    }
    ctx.strokeStyle = "#333";
    ctx.lineWidth = 1 * dpr;
    ctx.strokeRect(ox, oy, side, side);
    return;
  }

  if (pf.rung === "mumble") {
    els.matrixTitle.innerHTML = `UNIGRAM PRIOR · <b>context-blind @[G: [65]]</b>`;
    els.matrixSub.textContent = "0 × 0 · NO CONTEXT";
    ctx.fillStyle = "#888";
    ctx.font = `${11 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("mumble ignores x[0..15] — zero attention routing", w / 2, h / 2 - 8 * dpr);
    ctx.fillStyle = "#555";
    ctx.fillText("switch to parrot or talk to inspect context routing", w / 2, h / 2 + 10 * dpr);
    return;
  }

  els.matrixTitle.innerHTML = `CAUSAL SOFT SELECTION · <b>%[j; √32] (M[i, j] − (Wq x_i)·(Wk x_j))</b>`;
  els.matrixSub.textContent = `16 × 16 · HEAD 0`;

  const attn = pf.attn;
  if (!attn) return;

  const padL = 24 * dpr;
  const padT = 22 * dpr;
  const padR = 8 * dpr;
  const padB = 10 * dpr;
  const side = Math.max(32, Math.min(w - padL - padR, h - padT - padB));
  const ox = padL + Math.floor((w - padL - padR - side) / 2);
  const oy = padT + Math.floor((h - padT - padB - side) / 2);
  const cell = side / 16;

  ctx.font = `${10 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  const chars = Array.from(pf.windowStr);
  for (let i = 0; i < 16; i++) {
    const lbl = fmtChar(chars[i] || " ");
    ctx.fillStyle = ui.hoverAttnCell?.c === i ? "#ffffff" : "#9a9aa4";
    ctx.fillText(lbl, ox + (i + 0.5) * cell, oy - 9 * dpr);
    ctx.fillStyle = ui.hoverAttnCell?.r === i ? "#ffffff" : "#9a9aa4";
    ctx.fillText(lbl, ox - 10 * dpr, oy + (i + 0.5) * cell);
  }

  for (let r = 0; r < 16; r++) {
    for (let c = 0; c < 16; c++) {
      const x = ox + c * cell;
      const y = oy + r * cell;
      if (c > r) {
        // Masked future cone (M[i, j] = 1e9 -> exp(-1e9/sqrt(32)) = 0)
        ctx.fillStyle = "#050507";
        ctx.fillRect(x, y, cell, cell);
      } else {
        const wgt = Math.max(0, Math.min(1, attn[r * 16 + c]));
        const lum = Math.round(Math.pow(wgt, 0.72) * 255);
        ctx.fillStyle = `rgb(${lum},${lum},${lum})`;
        ctx.fillRect(x + 0.5 * dpr, y + 0.5 * dpr, Math.max(1, cell - 1 * dpr), Math.max(1, cell - 1 * dpr));
      }
    }
  }

  ctx.strokeStyle = "#26262c";
  ctx.lineWidth = 1 * dpr;
  ctx.strokeRect(ox, oy, side, side);

  if (ui.hoverAttnCell) {
    const { r, c } = ui.hoverAttnCell;
    if (r >= 0 && r < 16 && c >= 0 && c < 16) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5 * dpr;
      ctx.strokeRect(ox + c * cell, oy + r * cell, cell, cell);
    }
  }

  els.attnCanvas._gridGeom = { ox, oy, side, cell, dpr, mode: pf.rung };
}

function renderBeliefBars() {
  const pf = ui.probeFrame;
  if (!pf || !pf.probs) return;
  const pairs = pf.probs.map((p, idx) => ({ idx, p, ch: ui.vocab[idx] ?? "?" }));
  pairs.sort((a, b) => b.p - a.p);
  const top = pairs.slice(0, 8);
  const maxP = Math.max(0.01, top[0]?.p || 1);

  const lastCh = fmtChar(pf.windowStr[pf.windowStr.length - 1] || " ");
  els.beliefHdr.textContent = `NEXT AFTER '${lastCh}'`;

  els.beliefBars.innerHTML = top
    .map((item) => {
      const pct = (item.p * 100).toFixed(1);
      const widthPct = Math.min(100, (item.p / maxP) * 100).toFixed(1);
      return `<div class="belief-row" data-token="${item.idx}">
        <span class="belief-ch" title="token #${item.idx}">${escapeHtml(fmtChar(item.ch))}</span>
        <div class="belief-track"><div class="belief-fill" style="width:${widthPct}%"></div></div>
        <span class="belief-pct">${pct}%</span>
      </div>`;
    })
    .join("");
}

function renderStorySample(promptStr, genStr, step) {
  els.sampleMeta.textContent = `${ui.rung} · step ${step.toLocaleString()} · ${genStr.length} chars`;
  const promptHtml = `<span class="tok-prompt">${escapeHtml(promptStr)}</span>`;
  const charsHtml = Array.from(genStr)
    .map((ch, idx) => `<span class="tok-char" data-token="${idx}">${escapeHtml(ch)}</span>`)
    .join("");
  els.storyStream.innerHTML = `${promptHtml}<span class="tok-gen">${charsHtml}</span>`;

  // Record milestone evolution snapshot so readers see progression from gibberish -> prose
  const bucket =
    ui.rung !== "talk"
      ? `${ui.rung}:${step}`
      : step === 0
        ? "talk:0"
        : step < 30
          ? "talk:12"
          : step < 140
            ? "talk:90"
            : step < 600
              ? "talk:450"
              : step < 2500
                ? "talk:1000"
                : "talk:4000";

  const lossTag = ui.dteLoss != null ? ui.dteLoss : ui.dtrLoss;
  ui.evolutionSnapshots.set(bucket, {
    rung: ui.rung,
    step,
    loss: lossTag,
    preview: (promptStr + genStr).replace(/\s+/g, " ").slice(0, 74),
  });
  renderEvolutionTray();
}

function renderEvolutionTray() {
  const entries = Array.from(ui.evolutionSnapshots.values()).sort((a, b) => {
    const order = { mumble: 1, parrot: 2, talk: 3, taught: 4 };
    if (a.rung !== b.rung) return (order[a.rung] || 3) - (order[b.rung] || 3);
    return a.step - b.step;
  });
  els.evoList.innerHTML = entries
    .slice(-6)
    .map(
      (e) =>
        `<div class="evo-item" data-rung="${e.rung}" data-step="${e.step}" style="cursor:pointer" title="Click to jump to ${e.rung} step ${e.step}">
          <b>${escapeHtml(e.rung)}@${e.step}</b>
          <span>${escapeHtml(e.preview)}</span>
        </div>`
    )
    .join("");

  els.evoList.querySelectorAll(".evo-item").forEach((item) => {
    item.addEventListener("click", () => {
      const r = item.dataset.rung;
      const st = Number(item.dataset.step);
      selectRung(r, st);
    });
  });
}

// ---------------- Worker Lifecycle & Transport Controls ----------------

const worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });

worker.onmessage = (ev) => {
  const msg = ev.data || {};
  switch (msg.type) {
    case "initialized": {
      ui.vocab = msg.vocab;
      ui.backend = msg.backend;
      ui.adapterLabel = msg.adapterLabel;
      updateBackendBadge();
      renderSelSource();
      updateLadderTable();
      els.footerStatus.textContent = `Ready · corpus.txt (${msg.dtrWindows.toLocaleString()} Dtr / ${msg.dteWindows.toLocaleString()} Dte windows, V=${msg.vocabSize}) · ${msg.adapterLabel}`;
      break;
    }

    case "backend-status": {
      ui.backend = msg.backend;
      ui.adapterLabel = msg.adapterLabel;
      updateBackendBadge();
      if (msg.notice) {
        els.footerStatus.textContent = msg.notice;
        els.srLive.textContent = msg.notice;
      }
      break;
    }

    case "telemetry": {
      ui.rung = msg.rung;
      ui.playing = msg.playing;
      ui.step = msg.step;
      ui.stepsPerSec = msg.stepsPerSec || 0;
      ui.dtrLoss = msg.dtrLoss;
      ui.dteLoss = msg.dteLoss;
      ui.dtrHistory = msg.dtrHistory || [];
      ui.dteHistory = msg.dteHistory || [];

      syncHeaderControls();
      updateLadderTable();
      drawLossScope();
      break;
    }

    case "probe-frame": {
      ui.probeFrame = msg;
      if (msg.unsupported && msg.unsupported.length > 0) {
        const badChars = Array.from(new Set(msg.unsupported.map((u) => u.char))).join(" ");
        els.probeWarn.style.display = "inline-block";
        els.probeWarn.textContent = `stripped out-of-vocab: ${badChars}`;
      } else {
        els.probeWarn.style.display = "none";
      }
      drawAttentionMatrix();
      renderBeliefBars();
      renderStorySample(msg.samplePrompt, msg.sampleText, msg.step);
      break;
    }

    case "sample-token": {
      renderStorySample(msg.prompt, msg.generated, msg.step);
      break;
    }

    case "error": {
      els.footerStatus.textContent = `Worker error: ${msg.message}`;
      break;
    }

    default:
      break;
  }
};

function updateBackendBadge() {
  const isGpu = ui.backend === "webgpu";
  els.backendBadge.textContent = isGpu ? "WEBGPU F32" : "CPU FALLBACK";
  els.backendBadge.title = ui.adapterLabel;
  els.backendBadge.classList.toggle("gpu", isGpu);
  els.backendBadge.classList.toggle("cpu", !isGpu);
}

function syncHeaderControls() {
  els.rungBtns.forEach((btn) => {
    const active = btn.dataset.rung === ui.rung;
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });

  els.trainBtn.textContent = ui.playing ? "PAUSE" : "TRAIN LIVE";
  els.trainBtn.setAttribute("aria-pressed", ui.playing ? "true" : "false");

  const maxScrub = ui.rung === "mumble" ? 300 : ui.rung === "parrot" ? 600 : 4000;
  els.scrubSlider.max = String(maxScrub);
  els.scrubSlider.value = String(Math.min(maxScrub, ui.step));
  els.stepReadout.textContent = ui.step.toLocaleString();

  if (ui.playing && ui.stepsPerSec > 0) {
    els.rateBadge.textContent = `${ui.stepsPerSec.toFixed(1)} steps/s`;
  } else {
    els.rateBadge.textContent = ui.playing ? "STEPPING…" : "PAUSED";
  }
}

function selectRung(rung, step = undefined) {
  const prevRung = ui.rung;
  ui.rung = rung;
  if (prevRung !== rung) renderSelSource();
  syncHeaderControls();
  const lrDefault = rung === "mumble" || rung === "parrot" ? "0.1" : rung === "taught" ? "0.005" : "0.01";
  els.lrSelect.value = lrDefault;
  worker.postMessage({ type: "select-rung", rung, step });
}

els.rungBtns.forEach((btn) => {
  btn.addEventListener("click", () => selectRung(btn.dataset.rung));
});

els.trainBtn.addEventListener("click", () => {
  if (ui.playing) {
    worker.postMessage({ type: "pause" });
  } else {
    worker.postMessage({ type: "play", fromZero: false });
  }
});

els.fromZeroBtn.addEventListener("click", () => {
  if (ui.rung === "taught") {
    ui.rung = "talk";
    renderSelSource();
  }
  worker.postMessage({ type: "play", fromZero: true });
});

els.stepBtn.addEventListener("click", () => {
  worker.postMessage({ type: "step", count: 1 });
});

els.scrubSlider.addEventListener("input", () => {
  const target = Number(els.scrubSlider.value);
  els.stepReadout.textContent = target.toLocaleString();
  worker.postMessage({ type: "scrub-checkpoint", step: target });
});

els.settingsBtn.addEventListener("click", () => {
  const open = els.settingsPopover.classList.toggle("open");
  els.settingsBtn.setAttribute("aria-expanded", open ? "true" : "false");
});

document.addEventListener("click", (e) => {
  if (
    els.settingsPopover.classList.contains("open") &&
    !els.settingsPopover.contains(e.target) &&
    e.target !== els.settingsBtn
  ) {
    els.settingsPopover.classList.remove("open");
    els.settingsBtn.setAttribute("aria-expanded", "false");
  }
});

els.backendSelect.addEventListener("change", () => {
  worker.postMessage({
    type: "set-hyperparams",
    backendMode: els.backendSelect.value,
    resample: true,
  });
});

els.lrSelect.addEventListener("change", () => {
  worker.postMessage({
    type: "set-hyperparams",
    lr: Number(els.lrSelect.value),
  });
});

els.unitSelect.addEventListener("change", () => {
  ui.unit = els.unitSelect.value;
  updateLadderTable();
  drawLossScope();
});

els.seedSelect.addEventListener("change", () => {
  worker.postMessage({
    type: "set-hyperparams",
    sampleSeed: Number(els.seedSelect.value),
    resample: true,
  });
});

let probeTimer = null;
els.probeInput.addEventListener("input", () => {
  clearTimeout(probeTimer);
  probeTimer = setTimeout(() => {
    worker.postMessage({
      type: "sample-probe",
      probeText: els.probeInput.value,
      stream: false,
    });
  }, 60);
});

els.presetPrompt.addEventListener("change", () => {
  els.probeInput.value = els.presetPrompt.value;
  worker.postMessage({
    type: "sample-probe",
    probeText: els.probeInput.value,
    stream: true,
  });
});

els.tempSlider.addEventListener("input", () => {
  const t = Number(els.tempSlider.value);
  els.tempReadout.textContent = t.toFixed(2);
  worker.postMessage({
    type: "set-hyperparams",
    temperature: t,
    resample: true,
  });
});

els.resampleBtn.addEventListener("click", () => {
  const nextSeed = ((Date.now() & 0xffff) ^ 0xace1) >>> 0;
  worker.postMessage({
    type: "sample-probe",
    sampleSeed: nextSeed,
    stream: true,
  });
});

// Matrix hover inspection
els.attnCanvas.addEventListener("mousemove", (ev) => {
  const g = els.attnCanvas._gridGeom;
  const pf = ui.probeFrame;
  if (!g || !pf || (pf.rung !== "talk" && pf.rung !== "taught") || !pf.attn) {
    els.attnTooltip.style.display = "none";
    return;
  }
  const rect = els.attnCanvas.getBoundingClientRect();
  const mx = (ev.clientX - rect.left) * g.dpr;
  const my = (ev.clientY - rect.top) * g.dpr;
  const c = Math.floor((mx - g.ox) / g.cell);
  const r = Math.floor((my - g.oy) / g.cell);

  if (r >= 0 && r < 16 && c >= 0 && c < 16) {
    if (!ui.hoverAttnCell || ui.hoverAttnCell.r !== r || ui.hoverAttnCell.c !== c) {
      ui.hoverAttnCell = { r, c };
      drawAttentionMatrix();
      setHighlightGroup("attn");
    }
    const qCh = fmtChar(pf.windowStr[r] || " ");
    const kCh = fmtChar(pf.windowStr[c] || " ");
    const wgt = pf.attn[r * 16 + c];
    const sc = pf.scores ? pf.scores[r * 16 + c] : 0;
    els.attnTooltip.style.display = "block";
    els.attnTooltip.style.left = `${Math.min(window.innerWidth - 230, ev.clientX + 12)}px`;
    els.attnTooltip.style.top = `${Math.min(window.innerHeight - 80, ev.clientY + 12)}px`;
    if (c > r) {
      els.attnTooltip.textContent = `query i=${r} ('${qCh}') → key j=${c} ('${kCh}')\ncausal mask M[${r},${c}] = +1e9 · A[${r},${c}] = 0.0000`;
    } else {
      els.attnTooltip.textContent = `query i=${r} ('${qCh}') → key j=${c} ('${kCh}')\n(Wq x_i)·(Wk x_j)/√32 = ${sc.toFixed(3)}\nweight A[${r},${c}] = ${(wgt * 100).toFixed(1)}% (${wgt.toFixed(4)})`;
    }
  } else {
    if (ui.hoverAttnCell) {
      ui.hoverAttnCell = null;
      drawAttentionMatrix();
      setHighlightGroup(null);
    }
    els.attnTooltip.style.display = "none";
  }
});

els.attnCanvas.addEventListener("mouseleave", () => {
  ui.hoverAttnCell = null;
  els.attnTooltip.style.display = "none";
  setHighlightGroup(null);
  drawAttentionMatrix();
});

// Keyboard shortcuts: Space toggles Play/Pause when not typing in input
document.addEventListener("keydown", (ev) => {
  if (ev.target === els.probeInput || ev.target.tagName === "SELECT") return;
  if (ev.code === "Space" && ev.target.tagName !== "BUTTON") {
    ev.preventDefault();
    els.trainBtn.click();
  }
});

window.addEventListener("resize", () => {
  drawLossScope();
  drawAttentionMatrix();
});

// Render initial static `.sel` view immediately before worker finishes loading
renderSelSource();
updateLadderTable();
drawLossScope();

// Boot background worker; resolve corpus.txt both from `/viewer/` locally and root/viewer on GitHub Pages
const corpusUrls = [
  new URL("../corpus.txt", import.meta.url).href,
  new URL("./corpus.txt", import.meta.url).href,
];
const checkpointUrls = [new URL("./checkpoints.bin", import.meta.url).href];

// Seed evolution snapshots across talk's pre-baked trajectory on first load
worker.postMessage({
  type: "init",
  corpusUrls,
  checkpointUrls,
  initialRung: "talk",
  initialStep: 4000,
});
