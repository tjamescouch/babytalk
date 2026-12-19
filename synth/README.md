# The silicon path

Scripts that take `talk` — the ladder's transformer — all the way to
self-babbling Verilog, one verified stage at a time. The Stage 1 emitter
lives in [sel2rtl](https://github.com/tjamescouch/sel2rtl); this folder
holds export, quantisation feasibility, full-model integer reference,
RTL generation, and three-way verification (`qref.py == Icarus ==
owaveform`) for every stage.

```sh
python synth/export.py                     # Stage 0: train, export, verify, measure Q5.11
SEL2RTL=~/dev/sel2rtl python synth/gen.py  # Stage 1: emit talk_head.v + testbench
python synth/verify.py                     # Stage 1: Icarus == reference, bit for bit
python synth/qref.py                       # Stage 2: all-integer transformer + Gumbel-max
cd synth && python gen_lm.py && cd ..      # Stage 3: emit 34,112-weight talk_lm.v + hex ROMs
cd ../owaveform/tools/bench && node_modules/.bin/tsx ../../../babytalk/synth/sim.mjs
cd ../owaveform/tools/bench && node_modules/.bin/tsx ../../../babytalk/synth/sim_lm.mjs
python synth/render.py                     # Stage 1 waveform figure
python synth/render_lm.py                  # Stage 3 40-char storyteller waveform figure
python synth/render_attn.py                # held-out causal attention & next-char belief

python synth/gen_parrot.py                 # the parrot, both ways: post- and pre-trained
python synth/verify_parrot.py              # Icarus: both chips == reference, bit for bit
cd ../owaveform/tools/bench && node_modules/.bin/tsx ../../../babytalk/synth/sim_parrot.mjs
python synth/render_parrot.py              # the learning-curve figure
```

![The full storyteller babbling 40 characters on its own in owaveform](../figures/wave_lm.png)

## What runs today

- **Stage 0 — export** (`export.py`): trains `talk` from the repo's own
  sel sources, exports every weight, and re-runs the whole model in an
  independent numpy forward pass that must agree with sel (observed:
  `1.7e-14`). Quantising every weight to **Q5.11** yields **99.8%
  agreement** over 64 held-out windows.
- **Stage 1 — the prediction head** (`gen.py` + `verify.py` +
  `sim.mjs` + `render.py`): the 65×64 output matvec plus a hardware
  argmax, as a sequential fixed-point MAC engine (one multiply per
  cycle). Icarus reproduces the reference integer logits **bit for bit**
  on 8 held-out probes, and
  [owaveform](https://github.com/tjamescouch/owaveform) agrees on every
  argmax (`wave_head.png`).
- **Stage 2 — the integer transformer & sampler** (`qref.py`): the
  entire causal block in 32-bit signed integers — Q5.11 activations,
  clamp rails that statically prove every MAC product fits `< 2^31`
  with **zero** rail or saturating-adder engagements on real data, LUT
  `exp` and `rsqrt` (+ one Newton step), exact variance, and a 16-bit
  LFSR Gumbel-max sampler (`92.7%` top-1 agreement with float64 across
  1,024 held-out windows).
- **Stage 3 — the self-babbling storyteller RTL** (`gen_lm.py` +
  `sim_lm.mjs` + `render_lm.py`): `talk_lm.v` (`295` lines of Verilog),
  holding all `34,112` Q5.11 weights in `$readmemh` memory (`wmem`), one
  time-shared MAC, one 32-bit restoring divider, and a 21-state FSM that
  slides the 16-character window after each sampled character. Over **40
  generated characters** (`5,037,803` clock cycles, `50,378,035`
  simulation units), `qref.py`, Icarus Verilog, and `owaveform` match
  **byte for byte**, and `render_lm.py` draws `figures/wave_lm.png`
  directly from `owaveform`'s change lists.

![The prediction head picking next characters, simulated in owaveform](../figures/wave_head.png)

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
