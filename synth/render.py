"""The waveform figure: the compiled head simulated in owaveform, the
chip picking next characters. Draws real change lists (sim.mjs dumps
them), not an illustration.

    python synth/render.py            # after sim.mjs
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

trace = json.loads((OUT / "trace.json").read_text())
ref = json.loads((OUT / "talk_ref.json").read_text())
chars = ref["chars"]

# owaveform's logic-analyzer night (the sel2rtl render palette)
BG, PANEL, GRID = "#0b0e14", "#10141d", "#1c2330"
FG, DIM, WAVE, C0, C1 = "#c9d2e0", "#5c6878", "#43d9a3", "#4da3ff", "#ff9c54"

plt.rcParams.update({
    "font.family": "monospace", "text.color": FG,
    "axes.edgecolor": GRID, "xtick.color": DIM, "ytick.color": DIM,
})


def steps(name, signed=False):
    ch = trace["changes"][name]           # entries are [time, value, xmask]
    ts = [c[0] for c in ch] + [trace["endTime"]]
    vs = [c[1] - (1 << 32) if signed and c[1] >= (1 << 31) else c[1] for c in ch]
    vs.append(vs[-1] if vs else 0)
    return np.array(ts, dtype=float), np.array(vs, dtype=float)


def lane(ax, y, ts, vs, color, height=0.72):
    lo, hi = vs.min(), vs.max()
    span = (hi - lo) or 1.0
    ax.step(ts, y + height * (vs - lo) / span, where="post", color=color, lw=1.1)


fig = plt.figure(figsize=(13.0, 5.4), dpi=150)
fig.patch.set_facecolor(BG)
ax = fig.add_axes([0.085, 0.10, 0.895, 0.74])
ax.set_facecolor(PANEL)

names = [("clk", C0, False), ("check", C1, False),
         ("pred", FG, False), ("y57", WAVE, True), ("y59", DIM, True)]
labels = {"check": "answer #", "pred": "pred (char index)", "y57": "logit 't'", "y59": "logit 'w'"}
for row, (name, col, sg) in enumerate(names):
    y = (len(names) - 1 - row) * 1.25
    ts, vs = steps(name, signed=sg)
    lane(ax, y, ts, vs, col)
    ax.text(-0.012 * trace["endTime"], y + 0.3, labels.get(name, name),
            ha="right", va="center", fontsize=9.5, color=FG)

# annotate each answer the testbench checks with the character picked
pred_ts, pred_vs = steps("pred")
sample = 0
for t, v, *_ in trace["changes"]["check"]:
    if sample >= len(ref["argmax"]):
        continue
    idx = int(pred_vs[np.searchsorted(pred_ts, t, side="right") - 1])
    ch = chars[idx]
    show = {" ": "' '", "\n": "\\n"}.get(ch, ch)
    ctx = ref["context"][sample].replace("\n", " ")
    ax.annotate(f"{show}", (t, (len(names) - 3) * 1.25 + 0.95),
                color=C1, fontsize=12, fontweight="bold", ha="center")
    ax.annotate(f"...{ctx[-7:]}", (t, (len(names) - 1) * 1.25 + 1.15),
                color=DIM, fontsize=7, ha="center")
    assert idx == ref["argmax"][sample]      # the caption claim, checked here
    sample += 1

ax.set_xlim(-0.11 * trace["endTime"], trace["endTime"] * 1.035)
ax.set_ylim(-0.4, len(names) * 1.25 + 1.3)
ax.set_yticks([])
ax.set_xlabel("time  [sim units; one answer per clock]", fontsize=9, color=DIM)
ax.tick_params(labelsize=8)

fig.text(0.5, 0.955, "the chip picks the next character", ha="center",
         fontsize=14, color=FG, fontweight="bold")
fig.text(0.5, 0.895,
         "talk's prediction head compiled from SEL, simulated in owaveform -- "
         "8 held-out contexts, every pred equals the float model's argmax",
         ha="center", fontsize=9.5, color=DIM)

FIG.mkdir(exist_ok=True)
fig.savefig(FIG / "wave_head.png", facecolor=fig.get_facecolor())
print(f"wrote {FIG / 'wave_head.png'} ({sample} annotated predictions)")
assert sample == len(ref["argmax"])
