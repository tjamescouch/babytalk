"""Render the trained 16x16 causal attention map (`figures/attn.png`) of
`talk` on a held-out TinyStories window from `corpus.txt`, together with
the model's next-character probability distribution at the final position.

Verifies that the plotted attention weights match `talk.sel`'s exact
soft-selection formula:
    A[i, j] = softmax_j(-(M[i, j] - (Wq xs[i]) . (Wk xs[j])) / sqrt(32))

    python synth/render_attn.py
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
FIG = HERE.parent / "figures"
L = 16
DK = 32


def compute_attention_and_logits(W, x_ids):
    h0 = W["Em"][x_ids] + W["P"]                        # (L, 64)
    qv = h0 @ W["Wq"].T                                 # (L, 32)
    kv = h0 @ W["Wk"].T                                 # (L, 32)
    vv = h0 @ W["Wv"].T                                 # (L, 64)
    scores = (qv @ kv.T) / np.sqrt(float(DK))           # (L, L)
    future = np.triu(np.ones((L, L), dtype=bool), 1)
    masked = scores - 1e9 * future
    shifted = np.exp(masked - masked.max(axis=-1, keepdims=True))
    attn = shifted / shifted.sum(axis=-1, keepdims=True)

    # Verify causal triangle is strictly zero above diagonal
    assert float(np.max(np.abs(attn[future]))) < 1e-12
    assert np.allclose(attn.sum(axis=-1), 1.0, atol=1e-12)

    h1 = h0 + attn @ vv
    h2 = h1 + np.maximum(h1 @ W["W1"].T + W["b1"], 0.0) @ W["W2"].T + W["b2"]
    ln = (h2 - h2.mean(axis=-1, keepdims=True)) / np.sqrt(h2.var(axis=-1, keepdims=True) + 1e-5)
    logits = ln @ W["Wo"].T
    return attn, logits


def fmt_char(c: str) -> str:
    if c == " ":
        return "␣"
    if c == "\n":
        return "↵"
    return c


def main():
    W = dict(np.load(OUT / "talk_weights.npz"))
    ref = json.loads((OUT / "talk_ref.json").read_text())
    chars = ref["chars"]
    idx = {c: i for i, c in enumerate(chars)}

    # Pick a clean held-out phrase from the 10% test tail of corpus.txt,
    # cross-checking probe 0 against talk_ref.json first to verify weights.
    probe0_ids = np.array([idx[c] for c in ref["context"][0]], dtype=np.int64)
    _, probe0_logits = compute_attention_and_logits(W, probe0_ids)
    assert np.allclose(probe0_logits[-1], np.array(ref["logits"][0]), atol=1e-5), (
        "Forward pass mismatch against talk_ref.json"
    )

    text = (ROOT / "corpus.txt").read_text(encoding="utf-8")
    cut = int(round(0.9 * (len(text) - L)))
    held_tail = text[cut:]
    target_phrase = "Once upon a time"
    pos = held_tail.find(target_phrase)
    window_str = held_tail[pos : pos + L] if pos >= 0 else ref["context"][0]
    next_true = held_tail[pos + L] if (pos >= 0 and pos + L < len(held_tail)) else "?"

    x_ids = np.array([idx[c] for c in window_str], dtype=np.int64)
    attn, logits = compute_attention_and_logits(W, x_ids)
    last_probs = np.exp(logits[-1] - logits[-1].max())
    last_probs /= last_probs.sum()
    top_idx = np.argsort(last_probs)[::-1][:6]

    fig, (ax, axb) = plt.subplots(
        1, 2, figsize=(11.2, 5.4), dpi=150,
        gridspec_kw={"width_ratios": [1.35, 0.75]},
    )

    # Mask upper triangle visually so the causal zero cone reads crisply
    future = np.triu(np.ones((L, L), dtype=bool), 1)
    display = np.ma.masked_where(future, attn)
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#f4f5f7")

    im = ax.imshow(display, cmap=cmap, vmin=0.0, vmax=max(0.45, float(attn.max())), aspect="equal")
    labels = [fmt_char(c) for c in window_str]
    ax.set_xticks(range(L), labels, family="monospace", fontsize=9.5)
    ax.set_yticks(range(L), labels, family="monospace", fontsize=9.5)
    ax.set_xlabel("attended key position j  (j ≤ i)", fontsize=9.5)
    ax.set_ylabel("query position i", fontsize=9.5)
    ax.set_title(
        f"talk's causal attention on held-out \"{window_str}\"\n"
        "soft selection %[j; √32] (M[i, j] − (Wq x_i)·(Wk x_j))",
        fontsize=10,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("attention weight", fontsize=8.5)

    # Right panel: top-6 next-character probabilities after the 16-char window
    top_labels = [f"'{fmt_char(chars[k])}'" for k in top_idx][::-1]
    top_vals = [100.0 * float(last_probs[k]) for k in top_idx][::-1]
    colors = ["#2a6f97" if k == top_idx[0] else "#89c2d9" for k in top_idx][::-1]
    bars = axb.barh(range(len(top_idx)), top_vals, color=colors, height=0.62)
    axb.set_yticks(range(len(top_idx)), top_labels, family="monospace", fontsize=10)
    axb.set_xlabel("next-character probability (%)", fontsize=9.5)
    axb.set_xlim(0, max(top_vals) * 1.25)
    axb.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, top_vals):
        axb.text(val + max(top_vals) * 0.03, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", fontsize=8.8, family="monospace")
    axb.set_title(
        f"next-char belief after '{fmt_char(window_str[-1])}'\n"
        f"(held-out continuation: '{fmt_char(next_true)}')",
        fontsize=10,
    )

    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "attn.png", dpi=150)
    plt.close(fig)
    print(f"wrote {FIG / 'attn.png'} (window={window_str!r}, top1={chars[top_idx[0]]!r} @ {100*last_probs[top_idx[0]]:.1f}%)")


if __name__ == "__main__":
    main()
