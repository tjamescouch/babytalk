"""The parrot, both ways onto silicon -- sel2rtl's two modes of
compilation, applied to babytalk's middle rung. Both chips are compiled
by sel2rtl from the SEL in synth/chips/; this file writes no design
Verilog, only their testbenches and the integer reference.

- **post-trained** (`parrot_post.v`, from `chips/parrot_post.sel`): SEL
  trains the letter-transition table, the quantized table is a constant
  of the program, and the chip reads one column of it per character and
  picks the next letter. The chip is born knowing.
- **pre-trained** (`parrot_pre.v`, from `chips/parrot_pre.sel`): the
  TRAINING is compiled. The file holds the objective and `via exact`;
  sel2rtl derives the learning rule -- for a bigram the cross-entropy
  argmin is won by the empirical transition counts, one increment per
  character -- and keeps the table in a block RAM. The chip starts
  empty and learns the corpus's spelling as it streams.

One testbench protocol (each step shows the chip the previous letter,
and the learner the letter that came; the prediction is scored against
that letter) and one integer reference in this file that predicts every
printed number bit for bit.

    python synth/gen_parrot.py      # trains parrot, builds both chips + TBs + reference

Writes synth/out/parrot_{post,pre}.v, their testbenches (full-size for
Icarus, short for owaveform), parrot_ref.json, and under
synth/out/parrot_build/ sel2rtl's own bit-exact benches.
"""
import json
import os
import pathlib
import shutil
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
CHIPS = HERE / "chips"
BUILD = OUT / "parrot_build"

sel2rtl_dir = pathlib.Path(os.environ.get("SEL2RTL", ROOT.parent / "sel2rtl"))
if not (sel2rtl_dir / "src" / "sel2rtl").is_dir():
    sys.exit(f"sel2rtl not found at {sel2rtl_dir}; set SEL2RTL=/path/to/sel2rtl")
sys.path.insert(0, str(sel2rtl_dir / "src"))

V = 65
FRAC = 11                      # Q5.11, the format the board work uses
LEARN_FULL, EVAL_FULL = 49152, 4096
LEARN_SHORT, EVAL_SHORT = 4096, 512
STEP_EVERY = 128
REFEREED = 256                 # letters sel2rtl's own bench checks bit for bit


# ---------------------------------------------------------------- train

def train():
    import sel
    src = "\n".join((ROOT / f).read_text() for f in
                    ("src/corpus.sel", "src/models/parrot.sel"))
    p = sel.Program(src, base_dir=str(ROOT / "src"))
    w = p.run("parrot")
    print(w)
    assert w.converged is not False
    return np.asarray(w["B"], dtype=np.float64)


def corpus_ids():
    """The corpus exactly as sel's text() tokenises it."""
    text = (ROOT / "corpus.txt").read_text()
    vocab = sorted(set(text))
    assert len(vocab) == V, f"vocabulary is {len(vocab)}, expected {V}"
    index = {t: i for i, t in enumerate(vocab)}
    return np.array([index[t] for t in text], dtype=np.int64), vocab


def quantize_rows(B):
    """Per-row shift to min 0 (argmax-invariant), Q5.11, unsigned 16-bit."""
    q = np.rint((B - B.min(axis=1, keepdims=True)) * (1 << FRAC)).astype(np.int64)
    assert q.min() >= 0 and q.max() < (1 << 16), (q.min(), q.max())
    # quantization must not move any row's argmax (lowest index wins)
    assert (q.argmax(axis=1) == B.argmax(axis=1)).all()
    return q


# ------------------------------------------------------------- reference

def frames(stream, n_learn, rom=None):
    """The chips' exact frame schedule, in integers. With rom, the
    post-trained chip; without, the counting learner. Returns per-frame
    predictions and the (step, hits) log the testbench prints."""
    counts = np.zeros((V, V), dtype=np.int64)
    table = rom if rom is not None else counts
    hits = ehits = 0
    steps, pred = [], None
    for t, ch in enumerate(stream):
        ch = int(ch)
        if t >= 1:                             # score last frame's prediction
            if pred == ch:
                if t < n_learn:
                    hits += 1
                else:
                    ehits += 1
            if t % STEP_EVERY == 0:
                steps.append((t, hits))
        if rom is None and t >= 1:             # the learning rule, whole
            counts[int(stream[t - 1]), ch] += 1
        row = table[ch]
        pred = int(row.argmax())               # ties: lowest index, like `>`
    assert counts.max() < (1 << 16)
    return hits, ehits, steps


# ------------------------------------------------------------------ RTL

def build_post(rom):
    """The chip born knowing, compiled by sel2rtl from chips/parrot_post.sel
    with the quantized table as its constant. Returns its word format."""
    from sel2rtl import slice as sl
    sc = json.loads((CHIPS / "parrot_post.json").read_text())
    sc["constants"] = {"Bt": (rom.T / (1 << FRAC)).tolist()}
    letters = [float(c) for c in range(V)]
    rep = sl.build(CHIPS / "parrot_post.sel", sc, BUILD,
                   {"c": [[c] for c in letters]})
    assert rep["max_error_vs_sel"] == 0.0, rep
    # sel2rtl's integers pick what frames() picks, for every letter
    d = sl.read_design((CHIPS / "parrot_post.sel").read_text(), sc)
    f = sc["format"]["fraction"]
    got = np.array(sl.reference_run(d, {"c__0": letters})["p__0"]) >> f
    assert (got == rom.argmax(axis=1)).all()
    shutil.copy(BUILD / "parrot_post.v", OUT / "parrot_post.v")
    return sc["format"]


def build_pre(stream):
    """The chip that learns, compiled by sel2rtl: the learning rule is
    derived from the objective in chips/parrot_pre.sel, and the program
    returns the letter the table ranks highest after c. Returns its word
    format and its clocks per letter."""
    from sel2rtl import derive
    from sel2rtl import slice as sl
    sc = json.loads((CHIPS / "parrot_pre.json").read_text())
    src = derive.derive_sgd((CHIPS / "parrot_pre.sel").read_text(),
                            ["c", "y"], REFEREED, "f")
    head = "f(c, y) = n\n"
    assert src.count(head) == 1, src
    src = src.replace(head, "f(c, y) = pred\n") + (
        f"        pred[t: 0..N] = 0.0 * pred[t-1] + "
        f"top(n[t-1] onehot(c[t-1], {V}))\n        pred[0] = 0\n")
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "parrot_pre.sel").write_text(src)
    data = {"c": [float(x) for x in stream[:REFEREED]],
            "y": [float(x) for x in stream[1:REFEREED + 1]]}
    rep = sl.build(BUILD / "parrot_pre.sel", sc, BUILD, data)
    assert rep["max_error_vs_sel"] == 0.0, rep
    shutil.copy(BUILD / "parrot_pre.v", OUT / "parrot_pre.v")
    return sc["format"], rep["schedule"]["clocks_per_step"]


def bench(dut, stream, n_learn, ref, fmt):
    """One testbench: at step t the chip sees letter t-1 (and the learner
    letter t, which it learns from); its prediction is scored against
    letter t. Prints the running count every STEP_EVERY characters and one
    RESULT line. Every number is predicted by frames() above, bit for bit."""
    n = len(stream)
    hits, ehits, steps = ref
    w, f = fmt["width"], fmt["fraction"]
    word = lambda i: f"{{{w - f - 7}'d0, stream[{i}], {f}'d0}}"  # noqa: E731
    init = [f"    stream[{i}] = 7'd{int(ch)};" for i, ch in enumerate(stream)]
    if dut == "parrot_pre":      # a step runs from start to done
        chip = [f"  wire done;",
                f"  {dut} dut(.clk(clk), .rst(rst), .start(start), .done(done),"
                " .in_c(prev), .in_y(cur), .r_pred(pred));"]
    else:                        # the answer is there two clocks on
        chip = ["  wire done = (c == 2);",
                f"  {dut} dut(.clk(clk), .rst(rst), .in_c__0(prev), .r_p__0(pred));"]
    return "\n".join([
        "// generated testbench: the chip vs the integer reference",
        "module tb;",
        "  reg clk;",
        "  reg rst;",
        "  reg start;",
        "  reg [31:0] c;",
        "  reg [31:0] t;",
        "  reg [31:0] hits;",
        "  reg [31:0] ehits;",
        f"  reg [6:0] stream [0:{n - 1}];",
        f"  wire [31:0] idx = (t < {n}) ? t : {n - 1};",
        f"  wire signed [{w - 1}:0] prev = {word('idx - 1')};",
        f"  wire signed [{w - 1}:0] cur = {word('idx')};",
        f"  wire signed [{w - 1}:0] pred;",
        *chip,
        "  always #5 clk = ~clk;",
        "  initial begin",
        "    clk = 0; rst = 1; start = 0; c = 0; t = 1; hits = 0; ehits = 0;",
        *init,
        "    #12 rst = 0;",
        "  end",
        "  always @(negedge clk) if (!rst) begin",
        "    start <= (c == 0);",
        "    if (done) begin",
        "      if (pred == cur) begin",
        f"        if (t < {n_learn}) hits = hits + 1; else ehits = ehits + 1;",
        "      end",
        f"      if (t % {STEP_EVERY} == 0) $display(\"STEP %0d %0d\", t, hits);",
        "      t = t + 1;",
        "      c <= 0;",
        f"      if (t == {n}) begin",
        f"        if (hits == {hits} && ehits == {ehits})",
        "          $display(\"RESULT OK hits=%0d ehits=%0d\", hits, ehits);",
        "        else",
        f"          $display(\"RESULT FAIL hits=%0d ehits=%0d want {hits} {ehits}\", hits, ehits);",
        "        $finish;",
        "      end",
        "    end else c <= c + 1;",
        "  end",
        "endmodule",
    ]) + "\n"


def main():
    OUT.mkdir(exist_ok=True)
    B = train()
    ids, vocab = corpus_ids()
    rom = quantize_rows(B)

    n_tr = int(0.9 * len(ids))
    full = np.concatenate([ids[:LEARN_FULL], ids[n_tr:n_tr + EVAL_FULL]])
    short = np.concatenate([ids[:LEARN_SHORT], ids[n_tr:n_tr + EVAL_SHORT]])

    refs = {}
    for tag, stream, n_learn in (("full", full, LEARN_FULL),
                                 ("short", short, LEARN_SHORT)):
        for kind, r in (("post", rom), ("pre", None)):
            refs[f"{kind}_{tag}"] = frames(stream, n_learn, r)

    post = build_post(rom)
    pre, clocks = build_pre(full)
    # a count is a whole number in the learner's word
    most = np.bincount(full[:-1] * V + full[1:]).max()
    assert most < (1 << (pre["width"] - pre["fraction"] - 1)), most

    for kind, fmt in (("post", post), ("pre", pre)):
        (OUT / f"parrot_{kind}_tb.v").write_text(bench(
            f"parrot_{kind}", full, LEARN_FULL, refs[f"{kind}_full"], fmt))
        (OUT / f"parrot_{kind}_otb.v").write_text(bench(
            f"parrot_{kind}", short, LEARN_SHORT, refs[f"{kind}_short"], fmt))

    (OUT / "parrot_ref.json").write_text(json.dumps({
        "frame": clocks + 2, "step_every": STEP_EVERY,
        "learn_full": LEARN_FULL, "eval_full": EVAL_FULL,
        "learn_short": LEARN_SHORT, "eval_short": EVAL_SHORT,
        **{k: {"hits": h, "ehits": e, "steps": s}
           for k, (h, e, s) in refs.items()},
    }))

    for tag, ev in (("full", EVAL_FULL), ("short", EVAL_SHORT)):
        post_, pre_ = refs[f"post_{tag}"], refs[f"pre_{tag}"]
        print(f"{tag}: post-trained held-out {post_[1]}/{ev} "
              f"({100 * post_[1] / ev:.1f}%), "
              f"learned-on-stream {pre_[1]}/{ev} ({100 * pre_[1] / ev:.1f}%)")
    print(f"sel2rtl built parrot_post.v and parrot_pre.v ({clocks} clocks a "
          "letter); wrote 4 benches, parrot_ref.json")


if __name__ == "__main__":
    main()
