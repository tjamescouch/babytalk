"""Build zero-backend browser workbench artifacts via sel2metal.

    SEL2METAL=/path/to/sel2metal python synth/build_viewer.py

Compiles `mumble`, `parrot`, and `talk` forward evaluation, symbolic reverse-mode
VJP (`'[theta]`), attention probe, and bias-corrected Adam update kernels directly
from the `.sel` ladder expressions into WebGPU WGSL + execution plan JSON, and
packs milestone checkpoints (`step 0..4,000`, `mumble`, `parrot`, and distilled
`taught`) into `viewer/checkpoints.bin` + `viewer/checkpoints.mjs`.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
VIEWER = ROOT / "viewer"
sys.path.insert(0, str(HERE))

import distill_taught as dt  # noqa: E402
import export  # noqa: E402

TALK_PARAM_ORDER = [
    ("embed0.Em", "Em", (65, 64), 0, 4160),
    ("posenc0.P", "P", (16, 64), 4160, 5184),
    ("attn0.Wq", "Wq", (32, 64), 5184, 7232),
    ("attn0.Wk", "Wk", (32, 64), 7232, 9280),
    ("attn0.Wv", "Wv", (64, 64), 9280, 13376),
    ("ffn0.W1", "W1", (128, 64), 13376, 21568),
    ("ffn0.b1", "b1", (128,), 21568, 21696),
    ("ffn0.W2", "W2", (64, 128), 21696, 29888),
    ("ffn0.b2", "b2", (64,), 29888, 29952),
    ("out0.Wo", "Wo", (65, 64), 29952, 34112),
]

MILESTONE_STEPS = [0, 12, 35, 90, 200, 450, 1000, 2200, 4000]


def find_sel2metal() -> str:
    for cand in (
        os.environ.get("SEL2METAL"),
        shutil.which("sel2metal"),
        "/Users/jamescouch/dev/sel2metal/build/sel2metal",
        str(ROOT.parent / "sel2metal" / "build" / "sel2metal"),
    ):
        if cand and pathlib.Path(cand).exists():
            return str(cand)
    raise SystemExit("Set SEL2METAL=/path/to/sel2metal.")


TRAINER_SEL = r"""
-- Lowered directly by sel2metal into WebGPU WGSL forward + symbolic VJP + Adam kernels.
-- Every architecture equation mirrors src/models/{mumble,parrot,talk}.sel.

V = 65
L = 16
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

adam_step_fn(th, g, m, v, cfg) = concat(concat(concat(th_new, m_new), v_new), g)
  where
    lr = cfg[0]
    t = cfg[1]
    m_new = 0.9 m + 0.1 g
    v_new = 0.999 v + 0.001 (g * g)
    m_hat = m_new / (1.0 - (0.9 ^ t))
    v_hat = v_new / (1.0 - (0.999 ^ t))
    th_new = th - lr * m_hat / (sqrt(v_hat) + 1e-8)

-- Rung 1: mumble (src/models/mumble.sel)
mumble_loss_fn(G, yb_in) = +[b] (+[i] xent(G, yb_in[b, i]) / L) / 64
mumble_eval = mumble_loss_fn(theta_mumble, yb)
mumble_train = concat(
  reshape(mumble_loss_fn(theta_mumble, yb), 1),
  adam_step_fn(theta_mumble, '[theta_mumble] mumble_loss_fn(theta_mumble, yb), m_mumble, v_mumble, adam_cfg)
)

-- Rung 2: parrot (src/models/parrot.sel)
parrot_loss_fn(th, xb_in, yb_in) = +[b] (+[i] xent(B[xb_in[b, i]], yb_in[b, i]) / L) / 64
  where B = reshape(th, 65, 65)
parrot_eval = parrot_loss_fn(theta_parrot, xb, yb)
parrot_train = concat(
  reshape(parrot_loss_fn(theta_parrot, xb, yb), 1),
  adam_step_fn(theta_parrot, '[theta_parrot] parrot_loss_fn(theta_parrot, xb, yb), m_parrot, v_parrot, adam_cfg)
)

-- Rung 3: talk (src/models/talk.sel)
unpack_Em(th) = reshape(th[0..4159], 65, 64)
unpack_P(th)  = reshape(th[4160..5183], 16, 64)
unpack_Wq(th) = reshape(th[5184..7231], 32, 64)
unpack_Wk(th) = reshape(th[7232..9279], 32, 64)
unpack_Wv(th) = reshape(th[9280..13375], 64, 64)
unpack_W1(th) = reshape(th[13376..21567], 128, 64)
unpack_b1(th) = th[21568..21695]
unpack_W2(th) = reshape(th[21696..29887], 64, 128)
unpack_b2(th) = th[29888..29951]
unpack_Wo(th) = reshape(th[29952..34111], 65, 64)

net_one(th, x) = out
  where
    Em = unpack_Em(th)
    P  = unpack_P(th)
    Wq = unpack_Wq(th)
    Wk = unpack_Wk(th)
    Wv = unpack_Wv(th)
    W1 = unpack_W1(th)
    b1 = unpack_b1(th)
    W2 = unpack_W2(th)
    b2 = unpack_b2(th)
    Wo = unpack_Wo(th)
    xs[i] = Em[x[i]] + P[i]
    y[i] = xs[i] + E[j ~ %[j; sqrt(32)] (M[i, j] - (Wq xs[i]) . (Wk xs[j]))] (Wv xs[j])
    z = map(\h. h + W2 relu(W1 h + b1) + b2)(y)
    out = map(\h. Wo norm(h))(z)

talk_loss_fn(th, xb_in, yb_in) =
  +[b] (+[i] xent(net_one(th, xb_in[b])[i], yb_in[b, i]) / L) / 64

attn_map_16(Wq, Wk, xs) = A
  where A[i, j] = (%[k: 0..15; sqrt(32)] (M[i, k] - (Wq xs[i]) . (Wk xs[k])))[j]

talk_eval = talk_loss_fn(theta_talk, xb, yb)
talk_train = concat(
  reshape(talk_loss_fn(theta_talk, xb, yb), 1),
  adam_step_fn(theta_talk, '[theta_talk] talk_loss_fn(theta_talk, xb, yb), m_talk, v_talk, adam_cfg)
)
talk_probe = concat(
  reshape(attn_map_16(unpack_Wq(theta_talk), unpack_Wk(theta_talk), map(\i. unpack_Em(theta_talk)[xp[i]] + unpack_P(theta_talk)[i])(pos)), -1),
  reshape(net_one(theta_talk, xp), -1)
)
"""


def build_wgsl_bundle(s2m: str) -> None:
    with tempfile.TemporaryDirectory() as d:
        td = pathlib.Path(d)
        np.savez(
            td / "in.npz",
            theta_mumble=np.zeros((65,)),
            m_mumble=np.zeros((65,)),
            v_mumble=np.zeros((65,)),
            theta_parrot=np.zeros((4225,)),
            m_parrot=np.zeros((4225,)),
            v_parrot=np.zeros((4225,)),
            theta_talk=np.zeros((34112,)),
            m_talk=np.zeros((34112,)),
            v_talk=np.zeros((34112,)),
            xb=np.zeros((64, 16)),
            yb=np.zeros((64, 16)),
            xp=np.zeros((16,)),
            adam_cfg=np.array([0.01, 1.0]),
        )
        sel_p = td / "trainer.sel"
        wgsl_p = td / "trainer.wgsl"
        plan_p = td / "trainer.json"
        sel_p.write_text(TRAINER_SEL)
        subprocess.run(
            [
                s2m,
                "emit",
                str(sel_p),
                "--data",
                str(td / "in.npz"),
                "--target",
                "wgsl",
                "--plan",
                str(plan_p),
                "-o",
                str(wgsl_p),
            ],
            check=True,
        )
        wgsl_src = wgsl_p.read_text()
        plan_raw = json.loads(plan_p.read_text())
        kept = [
            t
            for t in plan_raw["targets"]
            if t["name"].endswith(("_eval", "_train", "_probe"))
        ]
        for t in kept:
            for b in t["buffers"]:
                if (
                    "values" in b
                    and len(b["values"]) > 4
                    and len(set(b["values"])) == 1
                ):
                    b["fill"] = b["values"][0]
                    del b["values"]

        plan_json = json.dumps({"targets": kept}, separators=(",", ":"))
        out_mjs = (
            "// Generated by synth/build_viewer.py through sel2metal (`emit --target wgsl --plan`).\n"
            "// Do not edit by hand; edit the .sel definitions and re-run synth/build_viewer.py.\n\n"
            f"export const WGSL_SOURCE = {json.dumps(wgsl_src)};\n\n"
            f"export const WGSL_PLAN = {plan_json};\n"
        )
        (VIEWER / "trainer_wgsl.mjs").write_text(out_mjs)
        print(
            f"wrote viewer/trainer_wgsl.mjs ({len(wgsl_src):,}B WGSL, {len(plan_json):,}B plan)"
        )


def build_sel_sources_bundle() -> None:
    files = {
        "corpus": (ROOT / "src/corpus.sel").read_text(),
        "mumble": (ROOT / "src/models/mumble.sel").read_text(),
        "parrot": (ROOT / "src/models/parrot.sel").read_text(),
        "talk": (ROOT / "src/models/talk.sel").read_text(),
        "ladder": (ROOT / "src/ladder.sel").read_text(),
    }
    mjs = (
        "// Exact verbatim .sel sources from src/corpus.sel, src/models/*.sel, and src/ladder.sel.\n"
        "// Generated by synth/build_viewer.py and verified byte-identical in tests.\n\n"
        f"export const SEL_SOURCES = {json.dumps(files, indent=2)};\n"
    )
    (VIEWER / "sel_sources.mjs").write_text(mjs)
    print("wrote viewer/sel_sources.mjs")


def pack_talk_npz(d: dict[str, np.ndarray], prefix: str = "talk.") -> np.ndarray:
    parts = []
    for full_k, short_k, shape, lo, hi in TALK_PARAM_ORDER:
        key = f"{prefix}{full_k}" if f"{prefix}{full_k}" in d else short_k
        arr = np.asarray(d[key], dtype=np.float32).reshape(shape).ravel()
        assert arr.size == hi - lo
        parts.append(arr)
    vec = np.concatenate(parts).astype(np.float32)
    assert vec.size == 34112
    return vec


def unpack_talk_vec(vec: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for _, short_k, shape, lo, hi in TALK_PARAM_ORDER:
        out[short_k] = np.asarray(vec[lo:hi], dtype=np.float64).reshape(shape)
    return out


def eval_mumble_dte(G: np.ndarray, yb_te: np.ndarray) -> float:
    g = np.asarray(G, dtype=np.float64)
    lse = float(np.max(g) + np.log(np.sum(np.exp(g - np.max(g)))))
    return float(np.mean(lse - g[yb_te]))


def eval_parrot_dte(B_flat: np.ndarray, xb_te: np.ndarray, yb_te: np.ndarray) -> float:
    B = np.asarray(B_flat, dtype=np.float64).reshape(65, 65)
    mx = B.max(axis=-1, keepdims=True)
    lse = mx[..., 0] + np.log(np.exp(B - mx).sum(axis=-1))
    return float(np.mean(lse[xb_te] - B[xb_te, yb_te]))


def eval_talk_sub(
    vec: np.ndarray, tokens: np.ndarray, starts: np.ndarray
) -> float:
    W = unpack_talk_vec(vec)
    idx_off = np.arange(16)[None, :]
    total_nll, total_cnt = 0.0, 0
    for b0 in range(0, len(starts), 512):
        sb = starts[b0 : b0 + 512]
        xb = tokens[sb[:, None] + idx_off]
        yb = tokens[sb[:, None] + idx_off + 1]
        logits, _ = export.forward(W, xb, quantized=False)
        mx = logits.max(axis=-1, keepdims=True)
        lse = mx[..., 0] + np.log(np.exp(logits - mx).sum(axis=-1))
        chosen = np.take_along_axis(logits, yb[..., None], axis=-1)[..., 0]
        total_nll += float((lse - chosen).sum())
        total_cnt += int(chosen.size)
    return total_nll / total_cnt


def build_checkpoints(s2m: str) -> None:
    OUT.mkdir(exist_ok=True)
    _, chars, tokens, n_win, cut = dt.load_corpus_and_split()
    idx_off = np.arange(16)[None, :]
    starts_te = np.arange(cut, n_win, dtype=np.int64)
    starts_tr_probe = np.linspace(0, cut - 1, 2048, dtype=np.int64)
    xb_te = tokens[starts_te[:, None] + idx_off]
    yb_te = tokens[starts_te[:, None] + idx_off + 1]
    xb_tr_p = tokens[starts_tr_probe[:, None] + idx_off]
    yb_tr_p = tokens[starts_tr_probe[:, None] + idx_off + 1]

    # 1. Train mumble and parrot via sel2metal
    src_mp = "\n".join(
        (ROOT / f).read_text()
        for f in ("src/corpus.sel", "src/models/mumble.sel", "src/models/parrot.sel")
    )
    tmp_mp = ROOT / "src/_tmp_build_mp.sel"
    tmp_mp.write_text(src_mp)
    try:
        subprocess.run(
            [
                s2m,
                "run",
                str(tmp_mp),
                "mumble",
                "parrot",
                "--backend",
                "metal-f32",
                "--out",
                str(OUT / "_mp_chk.npz"),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    finally:
        tmp_mp.unlink(missing_ok=True)

    mp_npz = np.load(OUT / "_mp_chk.npz")
    mumble_w = np.asarray(mp_npz["mumble.G"], dtype=np.float32).ravel()
    parrot_w = np.asarray(mp_npz["parrot.B"], dtype=np.float32).ravel()
    mumble_dte = eval_mumble_dte(mumble_w, yb_te)
    mumble_dtr = eval_mumble_dte(mumble_w, yb_tr_p)
    parrot_dte = eval_parrot_dte(parrot_w, xb_te, yb_te)
    parrot_dtr = eval_parrot_dte(parrot_w, xb_tr_p, yb_tr_p)

    # 2. Train talk milestone checkpoints (0 .. 4000) via sel2metal
    src_talk = "\n".join(
        (ROOT / f).read_text() for f in ("src/corpus.sel", "src/models/talk.sel")
    )
    talk_milestones = []
    blobs: list[np.ndarray] = []
    offset_f32 = 0

    def add_blob(arr: np.ndarray) -> tuple[int, int]:
        nonlocal offset_f32
        a = np.asarray(arr, dtype=np.float32).ravel()
        start = offset_f32
        blobs.append(a)
        offset_f32 += int(a.size)
        return start, int(a.size)

    mumble_off, mumble_len = add_blob(mumble_w)
    parrot_off, parrot_len = add_blob(parrot_w)

    for st in MILESTONE_STEPS:
        if st == 0:
            rng0 = np.random.default_rng(42)
            parts0 = []
            for _, _, shape, lo, hi in TALK_PARAM_ORDER:
                if len(shape) >= 2:
                    a = rng0.normal(0.0, 1.0 / np.sqrt(float(shape[-1])), shape)
                else:
                    a = np.zeros(shape, dtype=np.float64)
                parts0.append(a.astype(np.float32).ravel())
            vec = np.concatenate(parts0).astype(np.float32)
        else:
            tmp_t = ROOT / f"src/_tmp_build_t{st}.sel"
            tmp_t.write_text(src_talk)
            out_p = OUT / f"_talk_step_{st}.npz"
            try:
                subprocess.run(
                    [
                        s2m,
                        "run",
                        str(tmp_t),
                        "talk",
                        "--via",
                        f"talk via adam(0.01, {st}) batch 64",
                        "--backend",
                        "metal-f32",
                        "--out",
                        str(out_p),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            finally:
                tmp_t.unlink(missing_ok=True)
            td_npz = np.load(out_p)
            vec = pack_talk_npz(td_npz, prefix="talk.")
        dtr_loss = eval_talk_sub(vec, tokens, starts_tr_probe)
        dte_loss = eval_talk_sub(vec, tokens, starts_te)
        off, ln = add_blob(vec)
        talk_milestones.append(
            {
                "step": st,
                "offset": off,
                "length": ln,
                "dtr_nats": round(dtr_loss, 5),
                "dte_nats": round(dte_loss, 5),
            }
        )
        print(
            f"  talk checkpoint step={st:4d}: Dtr={dtr_loss:.4f} nats/char | Dte={dte_loss:.4f} nats/char"
        )

    # 3. Distilled taught weights
    taught_path = OUT / "taught_weights.npz"
    if not taught_path.exists():
        raise SystemExit(
            f"Missing {taught_path}; run distillation first to export taught_weights.npz."
        )
    taught_npz = np.load(taught_path)
    taught_vec = pack_talk_npz(taught_npz, prefix="")
    taught_dtr = eval_talk_sub(taught_vec, tokens, starts_tr_probe)
    taught_dte = eval_talk_sub(taught_vec, tokens, starts_te)
    taught_off, taught_len = add_blob(taught_vec)
    print(
        f"  taught distilled (34,112 params): Dtr={taught_dtr:.4f} nats/char | Dte={taught_dte:.4f} nats/char"
    )

    all_f32 = np.concatenate(blobs).astype("<f4")
    bin_path = VIEWER / "checkpoints.bin"
    bin_path.write_bytes(all_f32.tobytes())

    meta = {
        "vocab": chars,
        "vocab_size": len(chars),
        "seq_len": 16,
        "n_windows": int(n_win),
        "dtr_windows": int(cut),
        "dte_windows": int(n_win - cut),
        "talk_layout": [
            {"name": short_k, "full": full_k, "shape": list(shape), "offset": lo, "length": hi - lo}
            for full_k, short_k, shape, lo, hi in TALK_PARAM_ORDER
        ],
        "rungs": {
            "mumble": {
                "params": 65,
                "steps": 300,
                "lr": 0.1,
                "batch": 64,
                "offset": mumble_off,
                "length": mumble_len,
                "dtr_nats": round(mumble_dtr, 5),
                "dte_nats": round(mumble_dte, 5),
            },
            "parrot": {
                "params": 4225,
                "steps": 600,
                "lr": 0.1,
                "batch": 64,
                "offset": parrot_off,
                "length": parrot_len,
                "dtr_nats": round(parrot_dtr, 5),
                "dte_nats": round(parrot_dte, 5),
            },
            "talk": {
                "params": 34112,
                "steps": 4000,
                "lr": 0.01,
                "batch": 64,
                "dtr_nats": talk_milestones[-1]["dtr_nats"],
                "dte_nats": talk_milestones[-1]["dte_nats"],
                "milestones": talk_milestones,
            },
            "taught": {
                "params": 34112,
                "steps": 4200,
                "lr": 0.008,
                "batch": 64,
                "offset": taught_off,
                "length": taught_len,
                "dtr_nats": round(taught_dtr, 5),
                "dte_nats": round(taught_dte, 5),
            },
        },
        "gaps": {
            "context_helps": round(mumble_dte - parrot_dte, 5),
            "attention_helps": round(parrot_dte - talk_milestones[-1]["dte_nats"], 5),
            "distillation_gain": round(talk_milestones[-1]["dte_nats"] - taught_dte, 5),
        },
    }
    assert meta["gaps"]["context_helps"] > 0
    assert meta["gaps"]["attention_helps"] > 0
    assert meta["gaps"]["distillation_gain"] > 0

    meta_mjs = (
        "// Generated by synth/build_viewer.py: checkpoint index and held-out Dte reference losses.\n"
        f"export const CHECKPOINT_META = {json.dumps(meta, indent=2)};\n"
    )
    (VIEWER / "checkpoints.mjs").write_text(meta_mjs)
    print(
        f"wrote viewer/checkpoints.bin ({bin_path.stat().st_size:,} bytes) and viewer/checkpoints.mjs"
    )


def main() -> None:
    VIEWER.mkdir(exist_ok=True)
    s2m = find_sel2metal()
    build_sel_sources_bundle()
    build_wgsl_bundle(s2m)
    build_checkpoints(s2m)


if __name__ == "__main__":
    main()
