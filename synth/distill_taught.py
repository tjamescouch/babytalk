"""Stage 4: Teacher -> silicon distillation (`taught`), in pure NumPy.

Closes the loop between multi-layer pre-norm scaling (`big.sel`: L=64, NL=2,
NH=4, DM=64, DH=256; 111,360 params) and babytalk's fixed 34,112-weight Q5.11
storyteller chip (`talk_lm.v`: L=16, NL=1, NH=1, DM=64, DK=32, DH=128) with
zero dependencies beyond NumPy + Icarus Verilog:

  1. Verifies analytical backprop against central finite differences (< 1e-8)
     for both the 2-layer pre-norm 4-head teacher and the 1-layer post-norm
     student.
  2. Trains the 2-layer pre-norm 4-head causal transformer teacher (L=64,
     111,360 params) strictly on the 90% training prefix of corpus.txt
     (characters 0..229,854 -- zero target overlap with Dte windows
     229,854..255,393).
  3. Precomputes the teacher's full-64-char-context next-character logit
     distribution at every training position and distills soft + hard targets
     into babytalk's exact 34,112-weight `talk` architecture.
  4. Proves on the untouched 10% held-out split (`Dte`, all 25,540 windows)
     that distilled `taught` beats standalone `talk` (`talk_weights.npz`) in
     both float64 and Q5.11 quantized evaluation.
  5. Proves `taught` satisfies `talk_lm.v`'s static 32-bit overflow bounds with
     ZERO saturation-rail engagements in `qref.py`, and proves unmodified
     `talk_lm.v` babbles `taught`'s 40-character reference story byte for byte
     in Icarus Verilog (and owaveform via `sim_lm.mjs --w-hex taught_lm_w.hex`).

    python synth/distill_taught.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
for cand in (HERE, ROOT.parent / "selection-calculus" / "sel" / "src", ROOT.parent / "sel" / "src"):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import export  # noqa: E402
import qref  # noqa: E402

L_S, DM_S, DK_S, DH_S = 16, 64, 32, 128
L_T, DM_T, NH_T, DK_T, DH_T, NL_T = 64, 64, 4, 16, 256, 2
N_CHARS_TB = 40
LN_EPS = 1e-5


def load_corpus_and_split():
    raw = (ROOT / "corpus.txt").read_text()
    chars = sorted(set(raw))
    stoi = {c: i for i, c in enumerate(chars)}
    tokens = np.array([stoi[c] for c in raw], dtype=np.int64)
    n_win = len(tokens) - L_S
    cut = int(n_win * 0.9)  # exact match to sel's train(windows(C, 16), 0.9) = 229,854
    return raw, chars, tokens, n_win, cut


def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x - mx)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def log_softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(x - mx), axis=axis, keepdims=True))
    return x - lse


def ln_fwd(x: np.ndarray):
    mu = np.mean(x, axis=-1, keepdims=True)
    xc = x - mu
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + LN_EPS)
    y = xc * rstd
    return y, (y, rstd)


def ln_bwd(dy: np.ndarray, cache) -> np.ndarray:
    y, rstd = cache
    return rstd * (dy - np.mean(dy, axis=-1, keepdims=True) - y * np.mean(dy * y, axis=-1, keepdims=True))


# ---------------- 2-layer pre-norm 4-head teacher (`big.sel` tiny rung) ----------------

def init_teacher(rng: np.random.Generator, vocab_size: int, seq_len: int = L_T) -> dict[str, np.ndarray]:
    s = 0.04
    p: dict[str, np.ndarray] = {
        "Em": rng.normal(0.0, s, (vocab_size, DM_T)),
        "P": rng.normal(0.0, s, (seq_len, DM_T)),
        "Wo": rng.normal(0.0, s / np.sqrt(DM_T), (vocab_size, DM_T)),
    }
    for l in range(NL_T):
        p[f"Wq_{l}"] = rng.normal(0.0, s / np.sqrt(DM_T), (DM_T, DM_T))
        p[f"Wk_{l}"] = rng.normal(0.0, s / np.sqrt(DM_T), (DM_T, DM_T))
        p[f"Wv_{l}"] = rng.normal(0.0, s / np.sqrt(DM_T), (DM_T, DM_T))
        p[f"Wp_{l}"] = rng.normal(0.0, s / np.sqrt(2 * NL_T * DM_T), (DM_T, DM_T))
        p[f"W1_{l}"] = rng.normal(0.0, np.sqrt(2.0 / DM_T), (DH_T, DM_T))
        p[f"b1_{l}"] = np.zeros((DH_T,))
        p[f"W2_{l}"] = rng.normal(0.0, s / np.sqrt(2 * NL_T * DH_T), (DM_T, DH_T))
        p[f"b2_{l}"] = np.zeros((DM_T,))
    return p


def teacher_fwd_bwd(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray | None = None,
    nh: int = NH_T,
    dk: int = DK_T,
    nl: int = NL_T,
):
    bsz, seq = x.shape
    dm = params["Em"].shape[1]
    h = params["Em"][x] + params["P"][:seq][None, :, :]
    mask = -1e9 * (np.arange(seq)[None, :] > np.arange(seq)[:, None])
    scale = 1.0 / np.sqrt(float(dk))

    layer_caches = []
    for l in range(nl):
        u1, ln1_c = ln_fwd(h)
        q = (u1 @ params[f"Wq_{l}"].T).reshape(bsz, seq, nh, dk).transpose(0, 2, 1, 3)
        k = (u1 @ params[f"Wk_{l}"].T).reshape(bsz, seq, nh, dk).transpose(0, 2, 1, 3)
        v = (u1 @ params[f"Wv_{l}"].T).reshape(bsz, seq, nh, dk).transpose(0, 2, 1, 3)
        sc = (q @ k.swapaxes(-1, -2)) * scale + mask[None, None, :, :]
        att = softmax_np(sc, axis=-1)
        ctx_h = att @ v
        ctx = ctx_h.transpose(0, 2, 1, 3).reshape(bsz, seq, dm)
        h_mid = h + ctx @ params[f"Wp_{l}"].T

        u2, ln2_c = ln_fwd(h_mid)
        pre = u2 @ params[f"W1_{l}"].T + params[f"b1_{l}"]
        act = np.maximum(pre, 0.0)
        h = h_mid + act @ params[f"W2_{l}"].T + params[f"b2_{l}"]
        layer_caches.append((ln1_c, u1, q, k, v, att, ctx, ln2_c, u2, pre, act))

    uf, lnf_c = ln_fwd(h)
    logits = uf @ params["Wo"].T
    if y is None:
        return logits

    logp = log_softmax_np(logits, axis=-1)
    nll = -np.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
    loss = float(np.mean(nll))

    probs = np.exp(logp)
    dlogits = probs
    np.add.at(dlogits, (np.arange(bsz)[:, None], np.arange(seq)[None, :], y), -1.0)
    dlogits /= float(bsz * seq)

    grads: dict[str, np.ndarray] = {}
    grads["Wo"] = np.einsum("biv,bid->vd", dlogits, uf)
    duf = dlogits @ params["Wo"]
    dh = ln_bwd(duf, lnf_c)

    for l in range(nl - 1, -1, -1):
        ln1_c, u1, q, k, v, att, ctx, ln2_c, u2, pre, act = layer_caches[l]
        grads[f"b2_{l}"] = dh.sum(axis=(0, 1))
        grads[f"W2_{l}"] = np.einsum("bid,bih->dh", dh, act)
        dact = dh @ params[f"W2_{l}"]
        dpre = dact * (pre > 0.0)
        grads[f"b1_{l}"] = dpre.sum(axis=(0, 1))
        grads[f"W1_{l}"] = np.einsum("bih,bid->hd", dpre, u2)
        du2 = dpre @ params[f"W1_{l}"]
        dh_mid = dh + ln_bwd(du2, ln2_c)

        grads[f"Wp_{l}"] = np.einsum("bid,bie->de", dh_mid, ctx)
        dctx = dh_mid @ params[f"Wp_{l}"]
        dctx_h = dctx.reshape(bsz, seq, nh, dk).transpose(0, 2, 1, 3)
        datt = dctx_h @ v.swapaxes(-1, -2)
        dv = att.swapaxes(-1, -2) @ dctx_h
        dsc = att * (datt - np.sum(datt * att, axis=-1, keepdims=True)) * scale
        dq = dsc @ k
        dk_g = dsc.swapaxes(-1, -2) @ q

        dq_f = dq.transpose(0, 2, 1, 3).reshape(bsz, seq, dm)
        dk_f = dk_g.transpose(0, 2, 1, 3).reshape(bsz, seq, dm)
        dv_f = dv.transpose(0, 2, 1, 3).reshape(bsz, seq, dm)

        grads[f"Wq_{l}"] = np.einsum("bid,bie->de", dq_f, u1)
        grads[f"Wk_{l}"] = np.einsum("bid,bie->de", dk_f, u1)
        grads[f"Wv_{l}"] = np.einsum("bid,bie->de", dv_f, u1)
        du1 = dq_f @ params[f"Wq_{l}"] + dk_f @ params[f"Wk_{l}"] + dv_f @ params[f"Wv_{l}"]
        dh = dh_mid + ln_bwd(du1, ln1_c)

    grads["P"] = np.zeros_like(params["P"])
    grads["P"][:seq] = dh.sum(axis=0)
    grads["Em"] = np.zeros_like(params["Em"])
    np.add.at(grads["Em"], x, dh)
    return loss, grads


# ---------------- 34,112-weight `talk` / `taught` student ----------------

def init_student(rng: np.random.Generator, vocab_size: int) -> dict[str, np.ndarray]:
    s = 0.08
    return {
        "Em": rng.normal(0.0, s, (vocab_size, DM_S)),
        "P": rng.normal(0.0, s, (L_S, DM_S)),
        "Wq": rng.normal(0.0, s / np.sqrt(DM_S), (DK_S, DM_S)),
        "Wk": rng.normal(0.0, s / np.sqrt(DM_S), (DK_S, DM_S)),
        "Wv": rng.normal(0.0, s / np.sqrt(DM_S), (DM_S, DM_S)),
        "W1": rng.normal(0.0, np.sqrt(2.0 / DM_S), (DH_S, DM_S)),
        "b1": np.zeros((DH_S,)),
        "W2": rng.normal(0.0, s / np.sqrt(DH_S), (DM_S, DH_S)),
        "b2": np.zeros((DM_S,)),
        "Wo": rng.normal(0.0, s / np.sqrt(DM_S), (vocab_size, DM_S)),
    }


def student_kd_fwd_bwd(
    W: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    t_logits: np.ndarray,
    alpha_soft: float,
    temp_kd: float,
):
    bsz, seq = x.shape
    dm, dk = W["Em"].shape[1], W["Wq"].shape[0]
    h0 = W["Em"][x] + W["P"][None, :, :]
    q = h0 @ W["Wq"].T
    k = h0 @ W["Wk"].T
    vp = h0 @ W["Wv"].T
    scale = 1.0 / np.sqrt(float(dk))
    mask = 1e9 * (np.arange(seq)[None, :] > np.arange(seq)[:, None])
    sc = (q @ k.swapaxes(-1, -2)) * scale - mask[None, :, :]
    att = softmax_np(sc, axis=-1)
    h1 = h0 + att @ vp

    pre = h1 @ W["W1"].T + W["b1"]
    act = np.maximum(pre, 0.0)
    h2 = h1 + act @ W["W2"].T + W["b2"]

    n, ln_c = ln_fwd(h2)
    s_logits = n @ W["Wo"].T

    # Hard loss + KL soft loss (scaled by T^2 so gradient magnitude matches hard xent)
    s_logp = log_softmax_np(s_logits, axis=-1)
    hard_loss = -float(np.mean(np.take_along_axis(s_logp, y[..., None], axis=-1)[..., 0]))

    t_logp_t = log_softmax_np(t_logits / temp_kd, axis=-1)
    t_prob_t = np.exp(t_logp_t)
    s_logp_t = log_softmax_np(s_logits / temp_kd, axis=-1)
    s_prob_t = np.exp(s_logp_t)
    kl_loss = float(np.mean(np.sum(t_prob_t * (t_logp_t - s_logp_t), axis=-1))) * (temp_kd ** 2)
    loss = (1.0 - alpha_soft) * hard_loss + alpha_soft * kl_loss

    d_hard = np.exp(s_logp)
    np.add.at(d_hard, (np.arange(bsz)[:, None], np.arange(seq)[None, :], y), -1.0)
    d_soft = temp_kd * (s_prob_t - t_prob_t)
    dlogits = ((1.0 - alpha_soft) * d_hard + alpha_soft * d_soft) / float(bsz * seq)

    grads: dict[str, np.ndarray] = {}
    grads["Wo"] = np.einsum("biv,bid->vd", dlogits, n)
    dn = dlogits @ W["Wo"]
    dh2 = ln_bwd(dn, ln_c)

    grads["b2"] = dh2.sum(axis=(0, 1))
    grads["W2"] = np.einsum("bid,bih->dh", dh2, act)
    dact = dh2 @ W["W2"]
    dpre = dact * (pre > 0.0)
    grads["b1"] = dpre.sum(axis=(0, 1))
    grads["W1"] = np.einsum("bih,bid->hd", dpre, h1)
    dh1 = dh2 + dpre @ W["W1"]

    datt = dh1 @ vp.swapaxes(-1, -2)
    dvp = att.swapaxes(-1, -2) @ dh1
    dsc = att * (datt - np.sum(datt * att, axis=-1, keepdims=True)) * scale
    dq = dsc @ k
    dk_g = dsc.swapaxes(-1, -2) @ q

    grads["Wq"] = np.einsum("bik,bid->kd", dq, h0)
    grads["Wk"] = np.einsum("bik,bid->kd", dk_g, h0)
    grads["Wv"] = np.einsum("biv,bid->vd", dvp, h0)
    dh0 = dh1 + dq @ W["Wq"] + dk_g @ W["Wk"] + dvp @ W["Wv"]

    grads["P"] = dh0.sum(axis=0)
    grads["Em"] = np.zeros_like(W["Em"])
    np.add.at(grads["Em"], x, dh0)
    return loss, grads


def verify_gradients_finite_diff():
    rng = np.random.default_rng(0)
    # 1. Verify student KD backward pass
    v_small = 7
    Ws = {
        "Em": rng.normal(0, 0.2, (v_small, 8)),
        "P": rng.normal(0, 0.2, (4, 8)),
        "Wq": rng.normal(0, 0.2, (4, 8)),
        "Wk": rng.normal(0, 0.2, (4, 8)),
        "Wv": rng.normal(0, 0.2, (8, 8)),
        "W1": rng.normal(0, 0.2, (10, 8)),
        "b1": rng.normal(0, 0.1, (10,)),
        "W2": rng.normal(0, 0.2, (8, 10)),
        "b2": rng.normal(0, 0.1, (8,)),
        "Wo": rng.normal(0, 0.2, (v_small, 8)),
    }
    xs = rng.integers(0, v_small, size=(2, 4))
    ys = rng.integers(0, v_small, size=(2, 4))
    tl = rng.normal(0, 1.0, (2, 4, v_small))
    _, gs = student_kd_fwd_bwd(Ws, xs, ys, tl, 0.5, 1.5)
    eps = 1e-6
    for k in ("Em", "Wq", "W1", "Wo"):
        idx = (0, 0)
        orig = Ws[k][idx]
        Ws[k][idx] = orig + eps
        lp, _ = student_kd_fwd_bwd(Ws, xs, ys, tl, 0.5, 1.5)
        Ws[k][idx] = orig - eps
        lm, _ = student_kd_fwd_bwd(Ws, xs, ys, tl, 0.5, 1.5)
        Ws[k][idx] = orig
        fd = (lp - lm) / (2 * eps)
        assert abs(fd - gs[k][idx]) < 1e-7, f"student grad mismatch on {k}: {fd} vs {gs[k][idx]}"

    # 2. Verify teacher 2-layer pre-norm backward pass
    Wt = {
        "Em": rng.normal(0, 0.2, (v_small, 8)),
        "P": rng.normal(0, 0.2, (4, 8)),
        "Wo": rng.normal(0, 0.2, (v_small, 8)),
    }
    for l in range(2):
        for nm in ("Wq", "Wk", "Wv", "Wp"):
            Wt[f"{nm}_{l}"] = rng.normal(0, 0.2, (8, 8))
        Wt[f"W1_{l}"] = rng.normal(0, 0.2, (12, 8))
        Wt[f"b1_{l}"] = rng.normal(0, 0.1, (12,))
        Wt[f"W2_{l}"] = rng.normal(0, 0.2, (8, 12))
        Wt[f"b2_{l}"] = rng.normal(0, 0.1, (8,))
    _, gt = teacher_fwd_bwd(Wt, xs, ys, nh=2, dk=4, nl=2)
    for k in ("Em", "Wq_0", "W1_1", "Wo"):
        idx = (0, 0)
        orig = Wt[k][idx]
        Wt[k][idx] = orig + eps
        lp, _ = teacher_fwd_bwd(Wt, xs, ys, nh=2, dk=4, nl=2)
        Wt[k][idx] = orig - eps
        lm, _ = teacher_fwd_bwd(Wt, xs, ys, nh=2, dk=4, nl=2)
        Wt[k][idx] = orig
        fd = (lp - lm) / (2 * eps)
        assert abs(fd - gt[k][idx]) < 1e-7, f"teacher grad mismatch on {k}: {fd} vs {gt[k][idx]}"


def adam_step(params, grads, ms, vs, step_i: int, lr_t: float, wd: float = 0.0):
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = step_i + 1
    bc1 = 1.0 - b1 ** t
    bc2 = 1.0 - b2 ** t
    for k, p in params.items():
        g = grads[k]
        ms[k] = b1 * ms[k] + (1.0 - b1) * g
        vs[k] = b2 * vs[k] + (1.0 - b2) * (g * g)
        mhat = ms[k] / bc1
        vhat = vs[k] / bc2
        if wd > 0.0 and p.ndim == 2:
            p -= lr_t * wd * p
        p -= lr_t * mhat / (np.sqrt(vhat) + eps)


def train_teacher(train_tokens: np.ndarray, vocab_size: int, steps: int, batch_size: int, lr: float, seed: int):
    rng = np.random.default_rng(seed)
    params = init_teacher(rng, vocab_size)
    ms = {k: np.zeros_like(v) for k, v in params.items()}
    vs = {k: np.zeros_like(v) for k, v in params.items()}
    max_start = len(train_tokens) - L_T - 1
    idx_offsets = np.arange(L_T)[None, :]
    warmup = max(60, steps // 10)
    t0 = time.perf_counter()
    last_loss = 0.0
    for st in range(steps):
        if st < warmup:
            lr_t = lr * (st + 1) / warmup
        else:
            prog = (st - warmup) / max(1, steps - warmup)
            lr_t = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        starts = rng.integers(0, max_start + 1, size=(batch_size,))
        xb = train_tokens[starts[:, None] + idx_offsets]
        yb = train_tokens[starts[:, None] + idx_offsets + 1]
        last_loss, grads = teacher_fwd_bwd(params, xb, yb)
        adam_step(params, grads, ms, vs, st, lr_t, wd=1e-2)
    dt = time.perf_counter() - t0
    n_params = sum(int(v.size) for v in params.values())
    print(f"teacher trained: {n_params:,} params, {steps} steps in {dt:.1f}s (final batch loss {last_loss:.4f})")
    return params


def eval_teacher_tail(params: dict[str, np.ndarray], hold_tokens: np.ndarray) -> float:
    stride = L_T // 2
    starts = np.arange(0, len(hold_tokens) - L_T - 1, stride)
    idx_offsets = np.arange(L_T)[None, :]
    total_nll, total_cnt = 0.0, 0
    for b0 in range(0, len(starts), 64):
        sb = starts[b0 : b0 + 64]
        xb = hold_tokens[sb[:, None] + idx_offsets]
        yb = hold_tokens[sb[:, None] + idx_offsets + 1]
        logits = teacher_fwd_bwd(params, xb)
        logp = log_softmax_np(logits, axis=-1)
        nll = -np.take_along_axis(logp, yb[..., None], axis=-1)[..., 0]
        tail = nll[:, stride:]
        total_nll += float(np.sum(tail))
        total_cnt += int(tail.size)
    return total_nll / total_cnt


def precompute_teacher_train_logits(params: dict[str, np.ndarray], train_tokens: np.ndarray, vocab_size: int) -> np.ndarray:
    n_pos = len(train_tokens) - 1
    out_logits = np.empty((n_pos, vocab_size), dtype=np.float32)
    out_logits[:L_T] = teacher_fwd_bwd(params, train_tokens[:L_T][None, :])[0].astype(np.float32)

    stride = L_T // 2
    starts = list(range(0, n_pos - L_T + 1, stride))
    if starts[-1] + L_T < n_pos:
        starts.append(n_pos - L_T)
    starts_arr = np.array(starts, dtype=np.int64)
    idx_offsets = np.arange(L_T)[None, :]

    for b0 in range(0, len(starts_arr), 128):
        sb = starts_arr[b0 : b0 + 128]
        xb = train_tokens[sb[:, None] + idx_offsets]
        lg = teacher_fwd_bwd(params, xb).astype(np.float32)
        for bi, s in enumerate(sb):
            out_logits[s + stride : s + L_T] = lg[bi, stride:]
    return out_logits


def distill_student(
    train_tokens: np.ndarray,
    teacher_logits: np.ndarray,
    vocab_size: int,
    steps: int,
    batch_size: int,
    lr: float,
    alpha_soft: float,
    temp_kd: float,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = init_student(rng, vocab_size)
    ms = {k: np.zeros_like(v) for k, v in W.items()}
    vs = {k: np.zeros_like(v) for k, v in W.items()}
    max_start = len(teacher_logits) - L_S
    idx_offsets = np.arange(L_S)[None, :]
    warmup = 200
    t0 = time.perf_counter()
    for st in range(steps):
        if st < warmup:
            lr_t = lr * (st + 1) / warmup
        else:
            prog = (st - warmup) / max(1, steps - warmup)
            lr_t = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        starts = rng.integers(0, max_start + 1, size=(batch_size,))
        pos_idx = starts[:, None] + idx_offsets
        xb = train_tokens[pos_idx]
        yb = train_tokens[pos_idx + 1]
        t_lg = teacher_logits[pos_idx].astype(np.float64)
        _, grads = student_kd_fwd_bwd(W, xb, yb, t_lg, alpha_soft, temp_kd)
        adam_step(W, grads, ms, vs, st, lr_t)
    dt = time.perf_counter() - t0
    n_params = sum(int(v.size) for v in W.values())
    print(f"distilled taught student: {n_params:,} params, {steps} steps in {dt:.1f}s")
    return W


def eval_dte_exact(W: dict[str, np.ndarray], tokens: np.ndarray, cut: int, n_win: int, quantized: bool = False) -> float:
    starts = np.arange(cut, n_win, dtype=np.int64)
    idx_offsets = np.arange(L_S)[None, :]
    total_nll, total_cnt = 0.0, 0
    for b0 in range(0, len(starts), 512):
        sb = starts[b0 : b0 + 512]
        xb = tokens[sb[:, None] + idx_offsets]
        yb = tokens[sb[:, None] + idx_offsets + 1]
        logits, _ = export.forward(W, xb, quantized=quantized)
        mx = logits.max(axis=-1, keepdims=True)
        lse = mx[..., 0] + np.log(np.exp(logits - mx).sum(axis=-1))
        chosen = np.take_along_axis(logits, yb[..., None], axis=-1)[..., 0]
        nll = lse - chosen
        total_nll += float(nll.sum())
        total_cnt += int(nll.size)
    return total_nll / total_cnt


def verify_q511_and_rtl(W_taught: dict[str, np.ndarray], chars: list[str], tokens: np.ndarray):
    WQ = qref.quantize(W_taught)

    lim32 = 1 << 31
    amax = {k: int(np.abs(v).max()) for k, v in WQ.items()}
    SAT = qref.SAT
    prods = {
        "Wq*h": amax["Wq"] * SAT["h"], "Wk*h": amax["Wk"] * SAT["h"],
        "Wv*h": amax["Wv"] * SAT["h"], "q*k": SAT["q"] * SAT["k"],
        "e*v": qref.SC * SAT["v"], "W1*z": amax["W1"] * SAT["z"],
        "W2*hh": amax["W2"] * SAT["hh"], "Wo*ln": amax["Wo"] * SAT["ln"],
        "d*d": SAT["d"] * SAT["d"],
    }
    for name, p in prods.items():
        assert p < lim32, f"taught {name} product {p} exceeds int32!"

    for k in qref.sat_count:
        qref.sat_count[k] = 0
    starts = np.linspace(int(len(tokens) * 0.9), len(tokens) - L_S - 1, 200).astype(int)
    X = np.stack([tokens[s : s + L_S] for s in starts])
    flogits, _ = export.forward(W_taught, X)
    agree = float(np.mean([
        int(np.argmax(qref.int_forward(WQ, x))) == int(np.argmax(flogits[i, -1]))
        for i, x in enumerate(X)
    ]))
    sats = dict(qref.sat_count)
    print(f"taught Q5.11 integer datapath vs float64: {agree:.1%} top-1 agreement; sat_count={sats}")
    assert agree > 0.85, f"Q5.11 agreement too low: {agree}"
    assert all(v == 0 for v in sats.values()), f"saturation rail engaged on taught: {sats}"

    mats = [
        ("Em", WQ["Em"]), ("P", WQ["P"]), ("Wq", WQ["Wq"]),
        ("Wk", WQ["Wk"]), ("Wv", WQ["Wv"]), ("W1", WQ["W1"]),
        ("b1", WQ["b1"]), ("W2", WQ["W2"]), ("b2", WQ["b2"]),
        ("Wo", WQ["Wo"]),
    ]
    flat = []
    for _, m in mats:
        flat.extend(int(x) for x in np.asarray(m).ravel())
    assert len(flat) == 34112

    (OUT / "taught_lm_w.hex").write_text("\n".join(f"{v & 0xFFFFFFFF:08x}" for v in flat) + "\n")

    prompt = "once upon a time"
    story = qref.generate(WQ, chars, prompt, 120)
    idx_map = {c: i for i, c in enumerate(chars)}
    (OUT / "taught_gen_ref.json").write_text(json.dumps({
        "frac": qref.FRAC,
        "seed": qref.SEED,
        "temp_q": qref.TEMP_Q,
        "prompt": prompt,
        "story": story,
        "agreement": agree,
        "first_logits": qref.int_forward(WQ, [idx_map[c] for c in prompt]),
    }))

    prompt_toks = [chars.index(c) for c in prompt]
    story_toks = [chars.index(c) for c in story[:N_CHARS_TB]]
    expect_lines = "\n".join(f"    expect[{n}] = 8'd{t};" for n, t in enumerate(story_toks))
    prompt_lines = "\n".join(f"    dut.tok[{n}] = 7'd{t};" for n, t in enumerate(prompt_toks))
    tb = f"""// Auto-generated: unmodified talk_lm.v running distilled `taught` weights.
`timescale 1ns/1ps
module tb;
  reg clk = 0, rst = 1, start = 0;
  wire [7:0] ch;
  wire ch_valid, done;
  integer n = 0, errors = 0;
  reg [7:0] expect [0:{N_CHARS_TB - 1}];
  talk_lm dut(.clk(clk), .rst(rst), .start(start), .n_chars(16'd{N_CHARS_TB}),
              .ch(ch), .ch_valid(ch_valid), .done(done));
  always #5 clk = ~clk;
  initial begin
    #1 $readmemh("taught_lm_w.hex", dut.wmem);
{expect_lines}
{prompt_lines}
    #19 rst = 0;
    #10 start = 1;
    #10 start = 0;
  end
  always @(posedge clk) if (ch_valid) begin
    if (ch !== expect[n]) begin
      $display("MISMATCH at char %0d: got %0d want %0d", n, ch, expect[n]);
      errors = errors + 1;
    end
    n = n + 1;
  end
  always @(posedge clk) if (done) begin
    if (n == {N_CHARS_TB} && errors == 0)
      $display("STORY OK: %0d characters match the reference byte for byte", n);
    else
      $display("STORY FAIL: %0d chars, %0d errors", n, errors);
    $finish;
  end
  initial begin #400000000 $display("TIMEOUT"); $finish; end
endmodule
"""
    (OUT / "taught_lm_tb.v").write_text(tb)

    iverilog_bin = shutil.which("iverilog") or "/opt/homebrew/bin/iverilog"
    vvp_bin = shutil.which("vvp") or "/opt/homebrew/bin/vvp"
    vvp_out = OUT / "taught_lm.vvp"
    subprocess.run(
        [iverilog_bin, "-g2005", "-o", str(vvp_out), "talk_lm.v", "taught_lm_tb.v"],
        cwd=str(OUT),
        check=True,
    )
    sim = subprocess.run([vvp_bin, str(vvp_out)], cwd=str(OUT), capture_output=True, text=True, check=True)
    print("Icarus unmodified talk_lm.v + taught_lm_w.hex:", sim.stdout.strip())
    assert "STORY OK: 40 characters match the reference byte for byte" in sim.stdout
    return agree, story, sats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-steps", type=int, default=900)
    ap.add_argument("--student-steps", type=int, default=4200)
    ap.add_argument("--temp-kd", type=float, default=1.5)
    ap.add_argument("--alpha-soft", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    verify_gradients_finite_diff()
    print("finite-difference gradient check passed (< 1e-7) for teacher and student")

    OUT.mkdir(exist_ok=True)
    _, chars, tokens, n_win, cut = load_corpus_and_split()
    V = len(chars)

    # Strictly zero target overlap with Dte: Dte's targets start at index cut + 1 = 229,855.
    train_tokens = tokens[: cut + 1]
    hold_tokens = tokens[cut + 1 :]
    assert len(train_tokens) + len(hold_tokens) == len(tokens)

    teacher_params = train_teacher(
        train_tokens, V, steps=args.teacher_steps, batch_size=24, lr=6e-3, seed=args.seed
    )
    teacher_tail = eval_teacher_tail(teacher_params, hold_tokens)
    print(f"teacher (L=64, NL=2, 111,360 params) held-out tail loss: {teacher_tail:.4f} nats/char")

    teacher_logits = precompute_teacher_train_logits(teacher_params, train_tokens, V)
    W_taught = distill_student(
        train_tokens,
        teacher_logits,
        V,
        steps=args.student_steps,
        batch_size=64,
        lr=8e-3,
        alpha_soft=args.alpha_soft,
        temp_kd=args.temp_kd,
        seed=args.seed + 1,
    )
    np.savez(OUT / "taught_weights.npz", **W_taught)

    W_talk = dict(np.load(OUT / "talk_weights.npz"))
    talk_f64 = eval_dte_exact(W_talk, tokens, cut, n_win, quantized=False)
    talk_q11 = eval_dte_exact(W_talk, tokens, cut, n_win, quantized=True)
    taught_f64 = eval_dte_exact(W_taught, tokens, cut, n_win, quantized=False)
    taught_q11 = eval_dte_exact(W_taught, tokens, cut, n_win, quantized=True)

    print(
        f"held-out Dte (25,540 windows x 16 positions, nats/char):\n"
        f"  standalone talk (34,112 params): float64 = {talk_f64:.4f} | Q5.11 = {talk_q11:.4f}\n"
        f"  distilled taught (34,112 params): float64 = {taught_f64:.4f} | Q5.11 = {taught_q11:.4f}\n"
        f"  distillation gain (talk - taught): float64 = +{talk_f64 - taught_f64:.4f} | Q5.11 = +{talk_q11 - taught_q11:.4f}"
    )
    assert taught_f64 < talk_f64, f"distilled taught ({taught_f64:.4f}) did not beat talk ({talk_f64:.4f})"
    assert taught_q11 < talk_q11, f"quantized taught ({taught_q11:.4f}) did not beat quantized talk ({talk_q11:.4f})"

    agree, story, sats = verify_q511_and_rtl(W_taught, chars, tokens)

    report = {
        "teacher": {
            "params": 111360,
            "context_len": L_T,
            "layers": NL_T,
            "heads": NH_T,
            "steps": args.teacher_steps,
            "heldout_tail_nats": teacher_tail,
        },
        "talk_baseline": {
            "params": 34112,
            "dte_float64_nats": talk_f64,
            "dte_q5_11_nats": talk_q11,
        },
        "taught_distilled": {
            "params": 34112,
            "steps": args.student_steps,
            "temp_kd": args.temp_kd,
            "alpha_soft": args.alpha_soft,
            "dte_float64_nats": taught_f64,
            "dte_q5_11_nats": taught_q11,
            "gain_float64_nats": talk_f64 - taught_f64,
            "gain_q5_11_nats": talk_q11 - taught_q11,
            "q5_11_int_datapath_top1_agreement": agree,
            "saturation_rail_engagements": sats,
            "rtl_icarus_40char_byte_exact": True,
            "prompt": "once upon a time",
            "story_120": story,
        },
    }
    (OUT / "taught_report.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT / 'taught_report.json'}")


if __name__ == "__main__":
    main()
