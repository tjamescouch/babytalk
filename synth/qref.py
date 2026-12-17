"""Stage 2 of the silicon path: the WHOLE transformer as integer
arithmetic, plus the sampler -- the program the chip will run.

export.py proved the weights survive Q5.11; this stage proves the
datapath does: every activation, score, exponent, division and
layernorm step in the integers, using sel2rtl's block4 algorithms
(exp LUT with the -16 cutoff, restoring division, exact variance +
rsqrt LUT with one Newton step). Sampling is Gumbel-max: one LFSR draw
through a -log(-log u) LUT per logit, then argmax -- no softmax in
hardware, and a fixed seed means the chip tells the same story every
power-up, so the transcript is a CI pin, not a vibe.

    python synth/qref.py            # after export.py

Writes synth/out/talk_gen_ref.json: the integer weights' fingerprint,
the sampler constants, and the reference story the RTL must reproduce
byte for byte.
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
ROOT = HERE.parent

FRAC = 11                       # Q5.11 everywhere, as on the board
SC = 1 << FRAC
Q26 = 1 << 26
LUT_N = 1024
ELO = int(-16.0 * SC)
ELUT = [int(round(np.exp(-16.0 * (1 - i / LUT_N)) * SC)) for i in range(LUT_N)]
RLUT = [0] * 256 + [int(round((1.0 / np.sqrt((i + 0.5) * 8 / SC)) * SC))
                    for i in range(256, LUT_N)]
L, DM, DK, DH = 16, 64, 32, 128
ZS = 8                                         # layernorm pre-shift: scale-
#                                                invariant, sized so the
#                                                64-bit variance interval
#                                                bound closes (gen_lm.py)
SQS = int(round(SC / np.sqrt(DK)))             # 1/sqrt(dk) in Q5.11
FSH = 6                                        # log2(DM): the centering shift

# ------------------------------------------------------------- sampler
GLUT = [int(round(-np.log(-np.log((i + 0.5) / 256.0)) * SC))
        for i in range(256)]                   # Gumbel quantiles, Q5.11
TEMP_Q = int(round(0.8 * SC))                  # temperature 0.8
SEED = 0xACE1                                  # the story is this number


# saturation rails: the 32-bit overflow proof's clamps, mirrored exactly
# in the RTL. sat_count tracks engagements; the gate asserts none fire
# on real data -- the rails exist for the proof, not the signal.
SAT = {"h": 16383, "q": 2047, "k": 32767, "v": 32767,
       "z": 27647, "hh": 65535, "ln": 16383, "d": 5791}
sat_count = {k: 0 for k in SAT}
sat_count["acc"] = 0
I32MAX, I32MIN = (1 << 31) - 1, -(1 << 31)


def sat(x, rail):
    lim = SAT[rail]
    if x > lim:
        sat_count[rail] += 1
        return lim
    if x < -lim:
        sat_count[rail] += 1
        return -lim
    return x


def sacc(acc, prod):
    """A saturating int32 add: the MAC accumulator the RTL implements
    with pure 32-bit sign logic. Overflow is impossible by construction;
    the gate asserts it never ENGAGES on real data."""
    s = acc + prod
    if s > I32MAX:
        sat_count["acc"] += 1
        return I32MAX
    if s < I32MIN:
        sat_count["acc"] += 1
        return I32MIN
    return s


def dotsat(ws, xs):
    acc = 0
    for w, x in zip(ws, xs):
        acc = sacc(acc, int(w) * int(x))
    return acc


def lfsr_step(s):
    """16-bit maximal LFSR, taps 16,15,13,4 (Fibonacci)."""
    bit = ((s >> 0) ^ (s >> 2) ^ (s >> 3) ^ (s >> 5)) & 1
    return (s >> 1) | (bit << 15)


def sdiv(num, den):
    s = num < 0
    o = (-num if s else num) // den
    return -o if s else o


def quantize(W):
    return {k: np.rint(np.asarray(v) * SC).astype(np.int64)
            for k, v in W.items()}


def int_forward(WQ, toks):
    """Integer logits at the LAST position of a 16-token window --
    everything the generation loop needs, in the arithmetic the RTL
    will perform, in the same order."""
    h = [[sat(int(WQ["Em"][t][c]) + int(WQ["P"][i][c]), "h")
          for c in range(DM)] for i, t in enumerate(toks)]         # embed+pos
    q = [sat((dotsat(WQ["Wq"][d], h[L - 1]) >> FRAC) * SQS >> FRAC, "q")
         for d in range(DK)]                                       # 1/sqrt(dk)
    k = [[sat(dotsat(WQ["Wk"][d], h[j]) >> FRAC, "k") for d in range(DK)]
         for j in range(L)]
    v = [[sat(dotsat(WQ["Wv"][c], h[j]) >> FRAC, "v") for c in range(DM)]
         for j in range(L)]
    s = [dotsat(q, k[j]) >> FRAC for j in range(L)]
    m = max(s)
    esum, num = 0, [0] * DM
    for j in range(L):
        d = s[j] - m
        e = 0 if d <= ELO else ELUT[min(LUT_N - 1, (d - ELO) >> 5)]
        esum += e
        for c in range(DM):
            num[c] = sacc(num[c], e * v[j][c])
    att = [sdiv(num[c], esum) for c in range(DM)]
    z = [sat(int(h[L - 1][c]) + att[c], "z") for c in range(DM)]   # residual
    hh = [sat(max(0, (dotsat(WQ["W1"][u], z) >> FRAC) + int(WQ["b1"][u])), "hh")
          for u in range(DH)]
    f = [sacc(z[c], (dotsat(WQ["W2"][c], hh) >> FRAC) + int(WQ["b2"][c]))
         for c in range(DM)]                                       # residual
    # layernorm, 64 features, deviation-direct: d = zs - mean with d
    # clamped (the 32-bit proof rail), var = sum d^2 exact, rsqrt LUT +
    # one Newton step. With pre-scale 1 the output shift is 10 + kk:
    # out = d*y1 >> (10+kk) = d*SC/sqrt(var) = (d/sigma)*SC/8*8
    zs = [x >> ZS for x in f]                  # scale-invariant headroom
    mean = sum(zs) >> FSH
    c2 = [sat(x - mean, "d") for x in zs]
    var = sum(x * x for x in c2) + 1
    mm, kk = var, 0
    while mm >= (Q26 << 2):
        mm >>= 2
        kk += 1
    while mm < Q26:
        mm <<= 2
        kk -= 1
    m11 = mm >> 15
    y0 = RLUT[m11 >> 3]
    t = (((m11 * y0) >> FRAC) * y0) >> FRAC
    y1 = (y0 * (3 * SC - t)) >> (FRAC + 1)
    ln = []
    for x in c2:
        prod = x * y1
        sh = 10 + kk
        ln.append(sat((prod >> sh) if sh >= 0 else (prod << -sh), "ln"))
    return [dotsat(WQ["Wo"][t], ln) >> FRAC for t in range(len(WQ["Wo"]))]


def generate(WQ, chars, prompt, n, seed=SEED, temp_q=TEMP_Q):
    """The chip's program: slide the window, draw one Gumbel per logit,
    argmax, emit, repeat. Deterministic in (weights, prompt, seed)."""
    idx = {c: i for i, c in enumerate(chars)}
    toks = [idx[c] for c in prompt]
    assert len(toks) == L, f"prompt must be exactly {L} chars"
    out, s = [], seed
    for _ in range(n):
        logits = int_forward(WQ, toks)
        best, arg = None, 0
        for t, lg in enumerate(logits):
            s = lfsr_step(s)
            g = GLUT[(s >> 8) & 0xFF]
            noisy = lg + ((g * temp_q) >> FRAC)
            if best is None or noisy > best:
                best, arg = noisy, t
        out.append(arg)
        toks = toks[1:] + [arg]
    return "".join(chars[t] for t in out)


def main():
    import export                              # the float teacher

    W = dict(np.load(OUT / "talk_weights.npz"))
    ref = json.loads((OUT / "talk_ref.json").read_text())
    chars = ref["chars"]
    WQ = quantize(W)

    # gate 1: the integer DATAPATH (not just the weights) agrees with the
    # float teacher on next-char argmax over fresh corpus windows
    text = (ROOT / "corpus.txt").read_text()
    idx = {c: i for i, c in enumerate(chars)}
    toks = np.array([idx[c] for c in text], dtype=np.int64)
    starts = np.linspace(int(len(toks) * 0.9), len(toks) - L - 1, 200).astype(int)
    X = np.stack([toks[s:s + L] for s in starts])
    flogits, _ = export.forward(W, X)
    agree = np.mean([int(np.argmax(int_forward(WQ, x))) == int(np.argmax(flogits[i, -1]))
                     for i, x in enumerate(X)])
    print(f"integer datapath vs float teacher: next-char top-1 agreement "
          f"{agree:.1%} on {len(X)} windows")
    assert agree > 0.85
    print(f"saturation rails engaged: {sat_count} (must be all zero)")
    assert all(v == 0 for v in sat_count.values()), sat_count

    # gate 2: generation is deterministic, and the story is the reference
    prompt = "once upon a time"
    story = generate(WQ, chars, prompt, 220)
    assert story == generate(WQ, chars, prompt, 220)
    print(f"\n[{prompt}]{story}\n")

    (OUT / "talk_gen_ref.json").write_text(json.dumps({
        "frac": FRAC, "seed": SEED, "temp_q": TEMP_Q, "prompt": prompt,
        "story": story, "agreement": float(agree),
        "first_logits": int_forward(WQ, [idx[c] for c in prompt]),
    }))
    print(f"wrote {OUT / 'talk_gen_ref.json'}")


if __name__ == "__main__":
    main()
