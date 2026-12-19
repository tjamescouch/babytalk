"""The Stage 3 storyteller waveform figure: the full 34k-weight Q5.11
transformer + Gumbel-max sampler (talk_lm.v) simulated in owaveform,
babbling 40 characters on its own and matching qref.py and Icarus byte
for byte.

Draws real simulator change lists from synth/out/lm_trace.json (dumped
by sim_lm.mjs):
  - Top panel: all 40 autoregressive character emissions across 50.4M
    simulation units, annotated directly from ch_valid and ch.
  - Bottom panel: inside character 1's ~126k-cycle pass through all 21
    FSM states (embed+pos -> K/V/Q -> causal scores -> softmax LUT ->
    32-step restoring divider -> FFN -> exact variance + Newton rsqrt
    layernorm -> head + 16-bit LFSR Gumbel-max -> emit & slide).

    python synth/render_lm.py            # after sim_lm.mjs
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE.parent / "figures"

trace = json.loads((OUT / "lm_trace.json").read_text())
ref = json.loads((OUT / "talk_ref.json").read_text())
gref = json.loads((OUT / "talk_gen_ref.json").read_text())
chars = ref["chars"]

# owaveform's logic-analyzer night palette (matching synth/render.py)
BG, PANEL, GRID = "#0b0e14", "#10141d", "#1c2330"
FG, DIM, WAVE, C0, C1, C2 = "#c9d2e0", "#5c6878", "#43d9a3", "#4da3ff", "#ff9c54", "#c792ea"

plt.rcParams.update({
    "font.family": "monospace",
    "text.color": FG,
    "axes.edgecolor": GRID,
    "xtick.color": DIM,
    "ytick.color": DIM,
})


def steps_from(change_map, name, end_t, signed=False):
    ch = change_map[name]
    if not ch:
        return np.array([0.0, float(end_t)]), np.array([0.0, 0.0])
    ts = [c[0] for c in ch] + [end_t]
    vs = [c[1] - (1 << 32) if signed and c[1] >= (1 << 31) else c[1] for c in ch]
    vs.append(vs[-1])
    return np.array(ts, dtype=float), np.array(vs, dtype=float)


def lane(ax, y, ts, vs, color, height=0.72, lw=1.1):
    lo, hi = float(vs.min()), float(vs.max())
    span = (hi - lo) if hi > lo else 1.0
    ax.step(ts, y + height * (vs - lo) / span, where="post", color=color, lw=lw)


fig = plt.figure(figsize=(13.6, 7.2), dpi=150)
fig.patch.set_facecolor(BG)

# ---- Top panel: full 40-character autoregressive story run ----
ax_top = fig.add_axes([0.095, 0.54, 0.885, 0.31])
ax_top.set_facecolor(PANEL)

end_full = float(trace["endTime"])
top_lanes = [
    ("start", C0, False, "start"),
    ("ch_valid", C1, False, "ch_valid"),
    ("ch", FG, False, "ch (idx)"),
    ("done", WAVE, False, "done"),
]
for row, (sig, col, sg, lbl) in enumerate(top_lanes):
    y = (len(top_lanes) - 1 - row) * 1.18
    ts, vs = steps_from(trace["fullChanges"], sig, end_full, signed=sg)
    lane(ax_top, y, ts, vs, col, lw=1.15)
    ax_top.text(-0.012 * end_full, y + 0.34, lbl, ha="right", va="center", fontsize=9, color=FG)

emissions = trace["emissions"]
emitted_chars = []
for idx_e, em in enumerate(emissions):
    t = float(em["time"])
    ch_str = chars[int(em["index"])]
    emitted_chars.append(ch_str)
    disp = "␣" if ch_str == " " else ("↵" if ch_str == "\n" else ch_str)
    y_lbl = (len(top_lanes) - 2) * 1.18 + (0.94 if idx_e % 2 == 0 else 1.30)
    ax_top.text(t, y_lbl, disp, color=C1, fontsize=9.0, fontweight="bold", ha="center", va="bottom")

emitted_story = "".join(emitted_chars)
assert len(emissions) == 40 and emitted_story == gref["story"][:40], (
    f"Waveform story mismatch: {emitted_story!r} != {gref['story'][:40]!r}"
)

ax_top.text(
    0.012 * end_full,
    len(top_lanes) * 1.18 + 0.62,
    f"prompt: \"{gref['prompt']}\"  →  chip babbles: \"{emitted_story}\"",
    fontsize=9.2,
    color=WAVE,
    va="center",
)
ax_top.set_xlim(-0.02 * end_full, end_full * 1.02)
ax_top.set_ylim(-0.3, len(top_lanes) * 1.18 + 1.05)
ax_top.set_yticks([])
ax_top.set_xlabel("full 40-char run  [sim units; 10 units = 1 clock cycle]", fontsize=8.5, color=DIM)
ax_top.tick_params(labelsize=8)

# ---- Bottom panel: zoomed single-character transformer + sampler pass ----
ax_bot = fig.add_axes([0.095, 0.09, 0.885, 0.35])
ax_bot.set_facecolor(PANEL)

char1_end = float(emissions[0]["time"]) + 15000.0
zoom_lanes = [
    ("dut.state", C0, False, "FSM state"),
    ("dut.esum", WAVE, True, "attn esum"),
    ("dut.y1", C2, True, "LN rsqrt"),
    ("dut.lfsr", DIM, False, "Gumbel LFSR"),
    ("dut.best", C1, True, "head best"),
]
for row, (sig, col, sg, lbl) in enumerate(zoom_lanes):
    y = (len(zoom_lanes) - 1 - row) * 1.18
    ts, vs = steps_from(trace["zoomChanges"], sig, char1_end, signed=sg)
    mask = ts <= char1_end
    ts_c = np.append(ts[mask], char1_end)
    vs_c = np.append(vs[mask], vs[mask][-1] if np.any(mask) else 0.0)
    lane(ax_bot, y, ts_c, vs_c, col, lw=1.15)
    ax_bot.text(-0.012 * char1_end, y + 0.34, lbl, ha="right", va="center", fontsize=9, color=FG)

# Mark key FSM phase spans during character 1 from actual dut.state transitions
st_ch = [c for c in trace["zoomChanges"]["dut.state"] if c[0] <= char1_end]
seen_states = {}
for t_s, v_s, *_ in st_ch:
    if v_s not in seen_states:
        seen_states[v_s] = float(t_s)

y_row_lo = len(zoom_lanes) * 1.18 + 0.14
y_row_hi = len(zoom_lanes) * 1.18 + 0.62
phase_labels = [
    (2, "embed + K", y_row_hi, "left"),
    (3, "V", y_row_hi, "left"),
    (4, "Q + attn + div", y_row_hi, "right"),
    (9, "FFN1", y_row_lo, "left"),
    (10, "FFN2", y_row_hi, "left"),
    (18, "LN + head", y_row_lo, "right"),
]
for code, name, y_lbl, align in phase_labels:
    if code in seen_states:
        t_mark = seen_states[code]
        ax_bot.axvline(t_mark, color=GRID, lw=0.9, ls="--")
        dx = 0.005 * char1_end if align == "left" else -0.005 * char1_end
        ax_bot.text(t_mark + dx, y_lbl, name, fontsize=7.8, color=C0, ha=align, va="bottom")

t_emit0 = float(emissions[0]["time"])
ch0 = chars[int(emissions[0]["index"])]
ax_bot.axvline(t_emit0, color=C1, lw=1.2, ls=":")
ax_bot.text(
    t_emit0,
    len(zoom_lanes) * 1.18 + 1.08,
    f"emit '{ch0}' (idx {emissions[0]['index']})",
    fontsize=8.3,
    color=C1,
    fontweight="bold",
    ha="right",
    va="bottom",
)

ax_bot.set_xlim(-0.02 * char1_end, char1_end * 1.03)
ax_bot.set_ylim(-0.3, len(zoom_lanes) * 1.18 + 1.55)
ax_bot.set_yticks([])
ax_bot.set_xlabel(
    "inside character 1 (~126k cycles): 1 time-shared MAC + 1 restoring divider + Gumbel LFSR",
    fontsize=8.5,
    color=DIM,
)
ax_bot.tick_params(labelsize=8)

fig.text(
    0.5,
    0.955,
    "the storyteller on silicon: talk_lm.v simulated in owaveform",
    ha="center",
    fontsize=14,
    color=FG,
    fontweight="bold",
)
fig.text(
    0.5,
    0.905,
    "34,112 Q5.11 weights, all-32-bit datapath — 40 autoregressive characters match qref.py and Icarus byte for byte",
    ha="center",
    fontsize=9.5,
    color=DIM,
)

FIG.mkdir(exist_ok=True)
fig.savefig(FIG / "wave_lm.png", facecolor=fig.get_facecolor())
plt.close(fig)
print(f"wrote {FIG / 'wave_lm.png'} (verified 40/40 story bytes)")
