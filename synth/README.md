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
