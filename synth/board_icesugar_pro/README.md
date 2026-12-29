# 34,112-Weight TinyStories Transformer Storyteller on the iCESugar-Pro

Runs the full teacher-distilled Q5.11 causal TinyStories transformer (`taught_weights.npz`,
`34,112` weights: `65x64` token embedding + `16x64` positional embedding + causal self-attention
`Wq, Wk, Wv` + `128`-unit ReLU FFN `W1, b1, W2, b2` + exact integer LayerNorm + `65x64` output head
`Wo` + 16-bit Gumbel-max LFSR sampler) live on the Muse Lab **iCESugar-Pro** (`LFE5U-25F-6BG256C`).

![Live ECP5 LFE5U-25F silicon capture streaming 256 byte-exact TinyStories characters in owaveform](transformer_silicon_waveform.png)

**[Open Live Silicon Capture (`transformer_silicon_capture.vcd`) in `owaveform` →](https://tjamescouch.github.io/owaveform/?vcd=https://raw.githubusercontent.com/tjamescouch/babytalk/main/synth/board_icesugar_pro/transformer_silicon_capture.vcd)**

```text
iCESugar-Pro TinyStories Transformer (34,112 Q5.11 weights in ECP5 BRAM)
Port   : /dev/cu.usbmodem8402 (115200 8N1)
Prompt : 'Once upon a time'
--------------------------------------------------------------------------
[Once upon a time], but beening floh little got to play thing in the beeft
dog sound of the cup it. They of to meal. She her playing named in teddy
was a read them was to the her like togethere. He want the was a little
bown that of the put the park and muches and day and s
--------------------------------------------------------------------------
Streamed 256 characters from physical ECP5 silicon in 7.61 s (33.7 chars/sec)
BYTE-EXACT MATCH: all 256 silicon-generated characters match qref.py 100%!
```

## Why this fits cleanly inside `LFE5U-25F`

- **Synchronous BRAM weight & activation storage**: all `34,112` Q5.11 weights fit in signed 16-bit
  words (`[-3241, +3027]`) behind a single 1-cycle synchronous registered read port (`w_rd <= wmem[w_addr]`),
  mapping directly to Lattice ECP5 `DP16KD` block RAMs alongside synchronous `hmem`, `kmem`, `vmem`,
  `elut`, and `rlut`.
- **Single time-shared 32x32 signed multiplier**: muxes all state-exclusive multiplies onto one
  `mul_a * mul_b` unit (`4` `MULT18X18D` DSP blocks out of `28`).
- **100% bit-exact with `synth/qref.py`**: every clamp rail, saturating 32-bit `satadd`, 32-bit
  restoring division, rsqrt Newton step, and LFSR Gumbel draw matches `qref.int_forward` /
  `qref.generate` byte for byte.

## Build, Simulate, Flash, and Babble

```sh
make sim                                         # 40-char core + 115200 8N1 UART top vs qref.py
make bit                                         # yosys -> nextpnr-ecp5 -> ecppack => babytalk_lm.bit
icesprog babytalk_lm.bit                         # or: cp babytalk_lm.bit /Volumes/iCELink/
python3 babble.py --prompt "Once upon a time"    # live story stream + transformer_silicon_capture.vcd
python3 babble.py --prompt "There was a girl" --chunks 2   # stream 256 story chars live!
```

## Placed-and-routed utilization (ECP5 LFE5U-25F-6BG256C)

| Resource | Used | Available | Share |
|---|---:|---:|---:|
| `TRELLIS_COMB` | 5,111 (3,361 logic + 1,196 carry + 336 dist-RAM) | 24,288 | 21% |
| `TRELLIS_FF` | 1,210 | 24,288 | 4% |
| `DP16KD` (18 Kb BRAM) | 44 (`wmem` 34 + activations/LUTs 10) | 56 | 78% |
| `MULT18X18D` (18x18 DSP) | 3 | 28 | 10% |
| Placed & routed `Fmax` | **45.55 MHz** (board runs at 25.00 MHz, +82% margin) | | |
| Throughput at 25 MHz | **~33.7 chars/sec** (`742,373` clocks/char, ~3.80 s per 128-char burst) | | |

## UART Protocol (`115200 8N1`, `uart_rx_i = A9`, `uart_tx_o = B9`)

- `'G'` (`0x47`) or `'\n'`: reload default 16-char prompt (`"once upon a time"`), reset LFSR to
  `0xACE1`, and stream 128 generated story characters back to the host.
- `'P'` (`0x50`) + 16 ASCII bytes: load custom 16-character prompt into the transformer's sliding
  window, reset LFSR to `0xACE1`, and stream 128 generated story characters live.
- `'N'` (`0x4E`): continue babbling the next 128 characters from the live sliding window and LFSR.
- **RGB LED**: Red = receiving 16-char prompt, Blue = transformer thinking/streaming, Green = idle/ready.
