# The silicon path

Scripts that take `talk` — the ladder's transformer — toward Verilog,
one verified stage at a time. The emitter lives in
[sel2rtl](https://github.com/tjamescouch/sel2rtl); this folder holds
the babytalk side of the bridge: export, quantisation feasibility,
and generation plus a bit-exact referee for each stage.

```
python synth/export.py                     # train, export, verify, measure Q5.11
SEL2RTL=~/dev/sel2rtl python synth/gen.py  # emit talk_head.v + testbench
python synth/verify.py                     # Icarus: RTL == reference, bit for bit
cd ../owaveform/tools/bench && node_modules/.bin/tsx ../../../babytalk/synth/sim.mjs
python synth/render.py                     # the waveform figure, from real change lists

python synth/gen_parrot.py                 # the parrot, both ways: post- and pre-trained
python synth/verify_parrot.py              # Icarus: both chips == reference, bit for bit
python synth/render_parrot.py              # the learning-curve figure
```

![The chip picking next characters, simulated in owaveform](../figures/wave_head.png)

## What runs today

- **Stage 0 — export** (`export.py`): trains `talk` from the repo's own
  sel sources, exports every weight, and re-runs the whole model in an
  independent numpy forward pass that must agree with sel (observed:
  1.7e-14). Then the feasibility question: quantise every weight to
  **Q5.11** (the format sel2rtl's board work uses) and count next-char
  top-1 flips — observed **99.8% agreement** over 64 held-out windows,
  so Q5.11 carries the model.
- **Stage 1 — the prediction head** (`gen.py` + `verify.py` +
  `sim.mjs`): the 65×64 output matvec plus a hardware argmax, as a
  sequential fixed-point MAC engine (one multiply per cycle — the
  shape that can share DSPs, which is what the board needs). Two
  simulators referee it: Icarus must reproduce the reference integer
  logits **bit for bit** on 8 held-out probes, and
  [owaveform](https://github.com/tjamescouch/owaveform) must agree on
  every argmax — a three-way agreement (reference == Icarus ==
  owaveform), after which `render.py` draws the waveform figure above
  from owaveform's own change lists.

## The parrot pair -- both modes of compilation

![the empty chip catching the baked one inside a thousand characters](../figures/parrot_chip.png)

sel2rtl compiles two ways: **after** training (the solved weights baked
into the datapath) or **before** it (the training rule itself becomes
the circuit, and the chip keeps learning). The ladder's middle rung
gets both (`gen_parrot.py`):

- **`parrot_post.v`** -- SEL trains the letter-transition table, the
  rows are shifted and quantized (argmax-invariant, asserted), and the
  chip scans a 65-entry ROM row per character to pick the next letter.
- **`parrot_pre.v`** -- the training is compiled. A bigram's
  cross-entropy argmin is won by the empirical transition counts, so
  the whole learning rule is **one BRAM increment per character**. The
  chip starts from zeros and learns the corpus's spelling as it
  streams; by about a thousand characters its predictions ride the
  baked chip's line. On 4,096 held-out characters the last local run
  finished 30.3% to the baked chip's 29.8% -- the learner ahead,
  because counting IS the argmin while adam(600) only approximates
  it. CI retrains on every push and gates the gap at two points; the
  exact figures drift with the training seed, the proximity may not.

Both chips share one datapath shape -- a 65-cycle row scan, one memory
read per cycle, the style that fits a small FPGA -- and three referees:
the integer reference in `gen_parrot.py` predicts every number, Icarus
(`verify_parrot.py`) must reproduce all 415 learning-curve points and
both final counts **bit for bit** over the full 53,248-character
stream, and owaveform (`sim_parrot.mjs`) must do the same on the short
stream. The figure is drawn from those verified STEP lines, not from a
model of them.

## What is staged next

- **The attention block.** sel2rtl's `example_block.py` proves the
  integer attention recipe (shifted softmax over Q5.11 scores) at toy
  size; generalising its emitter to `attn(64, 32)` is the next stage.
- **Fitting a real device.** The board lesson from sel2rtl (F26): a
  naive emit wants hundreds of multipliers where the ECP5 has 28, so
  every stage here is generated in the one-MAC-per-cycle style from
  the start.

CI runs all three scripts on every push (the `synth` job), cloning
sel2rtl and simulating with Icarus.
