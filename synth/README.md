# The silicon path

Scripts that take `talk` — the ladder's transformer — all the way to
self-babbling Verilog, teacher-distilled Q5.11 ROMs, and Lattice ECP5
synthesis audits, one verified stage at a time. Stage 1 is compiled
from SEL by [sel2rtl](https://github.com/tjamescouch/sel2rtl); this folder
holds export, quantisation feasibility, full-model integer reference,
RTL generation, teacher-to-silicon distillation, ECP5 resource audits,
and three-way verification (`qref.py == Icarus == owaveform`).

```sh
python synth/export.py                     # Stage 0: train, export, verify, measure Q5.11
SEL2RTL=../sel2rtl python synth/gen.py     # Stage 1: compile head.sel to talk_head.v + testbench
python synth/verify.py                     # Stage 1: Icarus == reference == numpy, bit for bit
python synth/qref.py                       # Stage 2: all-integer transformer + Gumbel-max
cd synth && python gen_lm.py && cd ..      # Stage 3: emit 34,112-weight talk_lm.v + hex ROMs
cd ../owaveform/tools/bench && node_modules/.bin/tsx ../../../babytalk/synth/sim.mjs
cd ../owaveform/tools/bench && node_modules/.bin/tsx ../../../babytalk/synth/sim_lm.mjs
python synth/render.py                     # Stage 1 waveform figure
python synth/render_lm.py                  # Stage 3 40-char storyteller waveform figure
python synth/render_attn.py                # held-out causal attention & next-char belief
python synth/distill_taught.py             # Stage 4: teacher -> 34k-weight Q5.11 distillation
python synth/ecp5_audit.py                 # Stage 5: Lattice ECP5 Yosys + @owaveform/synth audit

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
  `sim.mjs` + `render.py`): the 65×64 output matvec plus the character
  it picks, written in SEL as [`head.sel`](head.sel) (two lines) and
  compiled by sel2rtl: one answer per clock, in a 22-bit Q.11 word proved
  never to overflow for any layernormed input.
  Icarus reproduces sel2rtl's integer logits **bit for bit** on 8
  held-out probes, numpy confirms them independently, and
  [owaveform](https://github.com/tjamescouch/owaveform) agrees on every
  pick (`wave_head.png`).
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
- **Stage 4 — teacher-to-silicon distillation** (`distill_taught.py`):
  trains a 2-layer pre-norm, 4-head, 64-character-context teacher
  (`111,360` weights, reaching `1.3129` nats/char strided-tail loss with
  zero target overlap into `Dte`), precomputes full-context soft logits,
  and distils them (`T = 1.5`, `alpha = 0.5`) into `talk`'s exact
  34,112-weight post-norm student. Across all `25,540` held-out `Dte`
  windows (`408,640` target characters), held-out loss drops from
  **`1.4829` to `1.4300` nats/char** in both float64 and Q5.11 (`+0.0530`
  nats/char gain), Q5.11 integer-datapath top-1 agreement reaches
  **`97.0%`** with **zero** saturation rail engagements across all 9
  clamp rails, and loading `taught_lm_w.hex` into **unmodified
  `talk_lm.v`** passes Icarus's 40-character autoregressive story test
  **byte for byte**.
- **Stage 5 — Lattice ECP5 FPGA synthesis audit** (`ecp5_audit.py` +
  `ecp5_owaveform.mjs`, Yosys `synth_ecp5`, measured on Yosys `0.72`):

| Module | Verilog file | `LUT4` | `TRELLIS_FF` | `MULT18X18D` (DSP) | RAM / ROM mapping & physical ECP5 board note |
| --- | --- | ---: | ---: | ---: | --- |
| `parrot_post` | `parrot_post.v` | 1,788 | 13 | 0 | Compiled by sel2rtl; the table is logic. Fits `LFE5U-25F` / `45F` / `85F` (`7.4%` of `25F` LUTs) |
| `parrot_pre` | `parrot_pre.v` | 362 | 228 | 2 | Compiled by sel2rtl; `15` `DP16KD` block RAMs (`27%` of `25F`'s 56) hold the table and the step's memory; `1.5%` of `25F` LUTs |
| `mlp_seq` | `talk_head.v` | — | 6 | 4 | `4` DSPs (`14%` of `25F`); `wmem` async read wire + 65-port `buf_a` load need 1-cycle sync BRAM port |
| `talk_lm` | `talk_lm.v` | — | 44 | **26** | **`26` DSPs fit `LFE5U-25F` (`28`), `45F` (`72`), `85F` (`156`)**; muxing the 9 state-exclusive `prod_*` wires onto one shared `32x32` multiplier drops DSPs from `26` → `4`, and wrapping `wmem` (`34,112` Q5.11 weights) in a 1-cycle synchronous 16-bit read maps weights to `34` `DP16KD` BRAMs (inside `LFE5U-25F`'s `56` `DP16KD` budget) |

![The prediction head picking next characters, simulated in owaveform](../figures/wave_head.png)

## The parrot pair -- both modes of compilation

![the empty chip catching the baked one inside a thousand characters](../figures/parrot_chip.png)

sel2rtl compiles two ways: **after** training (the solved weights baked
into the datapath) or **before** it (the training rule itself becomes
the circuit, and the chip keeps learning). The ladder's middle rung
gets both, and sel2rtl compiles both from the SEL in `synth/chips/`
(`gen_parrot.py` trains, calls sel2rtl, and writes only testbenches):

- **`parrot_post.v`**, from `chips/parrot_post.sel` -- SEL trains the
  letter-transition table, the rows are shifted and quantized
  (argmax-invariant, asserted), and the table is a constant of a
  one-line program, `pred(c) = [top(Bt onehot(c[0], 65))]`. The chip
  reads one column per character and picks the next letter.
- **`parrot_pre.v`**, from `chips/parrot_pre.sel` -- the training is
  compiled. The file holds the objective and `via exact`; sel2rtl
  derives the rule. A bigram's cross-entropy argmin is won by the
  empirical transition counts, so the whole learning rule is **one
  block-RAM increment per character**, 144 clocks a letter with the
  65-entry pick. The
  chip starts from zeros and learns the corpus's spelling as it
  streams; by about a thousand characters its predictions ride the
  baked chip's line. On 4,096 held-out characters the last local run
  finished 30.3% to the baked chip's 29.8% -- the learner ahead,
  because counting IS the argmin while adam(600) only approximates
  it. CI retrains on every push and gates the gap at two points; the
  exact figures drift with the training seed, the proximity may not.

Four referees: sel2rtl's own benches hold each chip to the integers of
its SEL (every letter for the baked chip; the learner's first 256
steps and then every entry of its memory); the integer reference in
`gen_parrot.py` predicts every number, Icarus
(`verify_parrot.py`) must reproduce all 415 learning-curve points and
both final counts **bit for bit** over the full 53,248-character
stream, and owaveform (`sim_parrot.mjs`) must do the same on the short
stream. The figure is drawn from those verified STEP lines, not from a
model of them.
