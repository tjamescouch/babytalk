"""The parrot pair's figure: the learning curve of the chip that starts
empty, climbing to the chip that was born knowing. Every point is a
STEP line the RTL printed and verify_parrot.py matched against the
integer reference bit for bit -- the curve is simulator output, not a
model of it.

    python synth/render_parrot.py        # after gen_parrot.py; writes the png
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE.parent / "figures"


def cumulative(steps):
    """Accuracy so far at each STEP line: hits / characters scored."""
    ts = np.array([t for t, _ in steps], dtype=float)
    hs = np.array([h for _, h in steps], dtype=float)
    return ts, hs / (ts - 1.0)


def main():
    ref = json.loads((OUT / "parrot_ref.json").read_text())
    post, pre = ref["post_full"], ref["pre_full"]
    n_ev = ref["eval_full"]

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    n_learn = ref["learn_full"]
    tp, ap = cumulative([s for s in post["steps"] if s[0] <= n_learn])
    tl, al = cumulative([s for s in pre["steps"] if s[0] <= n_learn])
    ax.plot(tp, 100 * ap, color="0.55", lw=1.6,
            label=f"post-trained: table baked from SEL's argmin "
                  f"(held-out {100 * post['ehits'] / n_ev:.1f}%)")
    ax.plot(tl, 100 * al, color="tab:blue", lw=2.2,
            label=f"pre-trained: starts empty, one BRAM increment per "
                  f"character (held-out {100 * pre['ehits'] / n_ev:.1f}%)")
    ax.set_xscale("log")
    ax.set_xlabel("characters streamed (log)")
    ax.set_ylabel("next-letter accuracy so far (%)")
    ax.set_title("two parrot chips: born knowing vs learning on the stream\n"
                 "every point verified bit for bit against the integer reference",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "parrot_chip.png", dpi=150)
    print(f"wrote {FIG / 'parrot_chip.png'}")


if __name__ == "__main__":
    main()
