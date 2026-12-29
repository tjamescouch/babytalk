# gradient-and-loss-verification

automated ci and differential referee flow proving that the `.sel` ladder's held-out losses strictly descend, symbolic vjp gradients match numerical and float64 references, and q5.11 silicon rtl matches byte for byte.

## flow

1. ci (`ladder` job in `.github/workflows/ladder.yml`) runs `sel run src/corpus.sel src/models/*.sel src/ladder.sel --show-all`, training `mumble`, `parrot`, and `talk` from scratch over `corpus.txt` and asserting that both `context_helps` and `attention_helps` evaluate strictly positive.
2. ci replays `transcripts/parrot.txt` through `sellab` to regenerate `figures/parrot.png` directly from `parrot`'s trained transition matrix.
3. ci (`synth` job) runs `sel2rtl/src/check_closed.py --downstream .` against `closed.json` to ensure no untracked hand-written verilog emitter has entered the repository.
4. `synth/export.py` trains `talk`, runs an independent numpy float64 forward pass on 64 held-out `Dte` windows asserting max logit difference `< 1e-3` (observed `~1.7e-14`), and checks q5.11 weight quantization top-1 agreement (`> 90%`, observed `99.8%`).
5. `synth/qref.py`, `synth/gen_lm.py`, `synth/gen_parrot.py`, and `synth/gen.py` verify the 32-bit integer transformer (`talk_lm.v`), prediction head (`talk_head.v`), and pre/post-trained `parrot` chips bit-for-bit and byte-for-byte across the python integer reference, icarus verilog, and `owaveform` (`synth/sim*.mjs`), then render real-trace figures (`figures/wave_head.png`, `figures/parrot_chip.png`, `figures/wave_lm.png`, `figures/attn.png`).
6. `synth/distill_taught.py` checks teacher and student analytical gradients against central finite differences (`< 1e-7`) and proves distilled `taught` beats standalone `talk` on all `25,540` `Dte` windows in both float64 and q5.11 with zero saturation-rail engagements.
7. browser trainer verification holds `sel2metal`-emitted wgsl forward losses and symbolic vjp parameter gradients against float64 central finite differences and `synth/export.py` (`< 1e-4` in f32) across `mumble`, `parrot`, and `talk` [not-implemented: webgpu browser trainer].

## failure modes

- seed or optimizer regression inverts a rung (`context_helps <= 0` or `attention_helps <= 0`): `awk` gate in `.github/workflows/ladder.yml` exits non-zero and blocks the build.
- any file in the repository contains the literal verilog module-closing keyword outside `closed.json`: `check_closed.py` fails immediately with `NEW EMITTER`.
- integer overflow or drift between `qref.py`, icarus verilog, and `owaveform`, or any q5.11 clamp rail firing (`sat_count > 0`): simulation assertions fail and refuse figure generation.
- wgsl vjp gradient or loss diverges from float64 reference beyond f32 tolerance: differential shader test fails and reports the first diverging tensor and index [not-implemented: webgpu browser trainer].
