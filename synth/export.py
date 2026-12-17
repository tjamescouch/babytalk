"""Stage 0 of the silicon path: train talk, export its weights, verify
them with an independent numpy forward pass, and measure whether Q5.11
fixed point is good enough to carry the model.

    python synth/export.py

Writes synth/out/talk_weights.npz and synth/out/talk_ref.json.
"""
import json
import pathlib

import numpy as np

import sel

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
FRAC = 11                      # Q5.11, the format the sel2rtl board uses
L = 16


def solve():
    src = "\n".join((ROOT / f).read_text() for f in
                    ("src/corpus.sel", "src/models/talk.sel"))
    p = sel.Program(src, base_dir=str(ROOT / "src"))
    w = p.run("talk")
    print(w)
    return p, w


def weights(w):
    keys = ["embed0.Em", "posenc0.P", "attn0.Wq", "attn0.Wk", "attn0.Wv",
            "ffn0.W1", "ffn0.b1", "ffn0.W2", "ffn0.b2", "out0.Wo"]
    return {k.split(".")[1]: np.asarray(w[k], dtype=np.float64) for k in keys}


def forward(W, x, quantized=False):
    """The whole net in numpy. With quantized=True every weight (and the
    head input) is rounded to Q5.11 first -- the feasibility probe."""
    def q(a):
        return np.rint(a * (1 << FRAC)) / (1 << FRAC) if quantized else a

    h = q(W["Em"])[x] + q(W["P"])                      # embed + posenc
    qv, kv = h @ q(W["Wq"]).T, h @ q(W["Wk"]).T
    sc = np.einsum("...id,...jd->...ij", qv, kv) / np.sqrt(32.0)
    mask = 1e9 * (np.arange(L)[None, :] > np.arange(L)[:, None])
    a = np.exp(sc - mask - (sc - mask).max(-1, keepdims=True))
    h = h + np.einsum("...ij,...jd->...id", a / a.sum(-1, keepdims=True),
                      h @ q(W["Wv"]).T)
    h = h + np.maximum(h @ q(W["W1"]).T + q(W["b1"]), 0) @ q(W["W2"]).T + q(W["b2"])
    n = (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5)
    return q(n) @ q(W["Wo"]).T, q(n)


def main():
    OUT.mkdir(exist_ok=True)
    p, w = solve()
    W = weights(w)

    # held-out windows straight from the program's own test split
    Xte = np.asarray(p.eval("Dte").take(np.arange(64))[0])
    net = p.fn("net")

    # the export is only real if an independent forward agrees with sel
    logits_np, head_in = forward(W, Xte)
    logits_sel = np.stack([np.asarray(net(x)) for x in Xte])
    gap = np.max(np.abs(logits_np - logits_sel))
    print(f"numpy forward vs sel, max |gap|: {gap:.2e}")
    assert gap < 1e-3

    # Q5.11 feasibility: quantize everything, count top-1 flips
    logits_q, head_in_q = forward(W, Xte, quantized=True)
    agree = float(np.mean(logits_q.argmax(-1) == logits_np.argmax(-1)))
    print(f"Q5.11 end-to-end: next-char top-1 agreement {agree:.1%} "
          f"on {Xte.shape[0]} held-out windows x {L} positions")
    assert agree > 0.9

    np.savez(OUT / "talk_weights.npz", **W)
    chars = sorted(set((ROOT / "corpus.txt").read_text()))
    ref = {
        "frac": FRAC,
        "chars": chars,
        "context": ["".join(chars[t] for t in Xte[i]) for i in range(8)],
        "head_in": [np.rint(head_in_q[i, -1] * (1 << FRAC)).astype(int).tolist()
                    for i in range(8)],
        "logits": [logits_np[i, -1].tolist() for i in range(8)],
        "argmax": [int(logits_np[i, -1].argmax()) for i in range(8)],
        "q_agreement": agree,
    }
    (OUT / "talk_ref.json").write_text(json.dumps(ref))
    print(f"wrote {OUT / 'talk_weights.npz'} and talk_ref.json")


if __name__ == "__main__":
    main()
