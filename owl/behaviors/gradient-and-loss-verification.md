# gradient-and-loss-verification

automated ci and differential referee flow proving that the `.sel` ladder's held-out losses strictly descend, symbolic gradients match numerical and `float64` references, and q5.11 simulation and physical ecp5 silicon match byte for byte.

## flow

1. CI runs `sel run src/corpus.sel src/models/*.sel src/ladder.sel --show-all`, training `mumble`, `parrot`, and `talk` from scratch over `corpus.txt` and asserting that both `context_helps` and `attention_helps` evaluate strictly positive.
2. CI replays `transcripts/parrot.txt` through `sellab` to regenerate `figures/parrot.png` directly from `parrot`'s trained transition matrix.
3. CI runs `sel2rtl/src/check_closed.py --downstream .` against `closed.json` to ensure no untracked hand-written hardware emitter has entered the repository.
4. `synth/export.py` trains `talk`, runs an independent `float64` forward pass on `64` held-out windows asserting maximum logit difference `< 1e-3` (observed `~1.7e-14`), and checks q5.11 weight quantization top-1 agreement (`> 90%`, observed `99.8%`).
5. the q5.11 verification suite simulates the 32-bit integer transformer, prediction head, and pre/post-trained `parrot` chips across the Python integer reference (`synth/qref.py`), Icarus simulation, and `owaveform`, asserting bit-exact and byte-exact parity before rendering real-trace waveform figures.
6. `synth/distill_taught.py` checks teacher and student analytical gradients against central finite differences (`< 1e-7`) and proves distilled `taught` beats standalone `talk` across all `25,540` held-out windows in both `float64` and q5.11 with zero saturation-rail engagements.
7. `synth/board_icesugar_pro/` verifies the BRAM-pipelined `LFE5U-25F` top-level and `115200 8N1` UART framing in simulation (`make sim`), builds the placed-and-routed ECP5 bitstream (`44/56` BRAMs, `3/28` DSPs, `45.55 MHz` `Fmax`), and validates `256` physical silicon-streamed characters at `33.7 chars/sec` byte-for-byte against `synth/qref.py` while capturing `transformer_silicon_capture.vcd` for `owaveform`.
8. browser trainer verification holds lowered WebGPU forward losses and symbolic reverse-mode gradients against `float64` central finite differences and `synth/export.py` (`< 1e-4` in `f32`) across `mumble`, `parrot`, and `talk`.

## failure modes

- seed or optimizer regression inverts a rung (`context_helps <= 0` or `attention_helps <= 0`): the CI ladder gate exits non-zero and blocks the build.
- any file in the repository contains the hardware module-closing keyword outside `closed.json`: `check_closed.py` fails immediately with `NEW EMITTER`.
- integer drift between `synth/qref.py`, Icarus simulation, `owaveform`, or physical `iCESugar-Pro` UART output—or any q5.11 saturation clamp rail firing (`sat_count > 0`): verification assertions fail and refuse figure or capture acceptance.
- WebGPU symbolic gradient or loss diverges from `float64` reference beyond `f32` tolerance: differential shader test fails and reports the first diverging tensor and index.
