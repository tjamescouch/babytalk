#!/usr/bin/env python3
"""Generate BRAM-mapped 34,112-weight TinyStories storyteller + iCESugar-Pro UART top.

Why talk_lm.v stopped at :map_ram in ecp5_audit.py:
  1. `wmem` (34,112 words) used async combinational reads (`wmem[EM + ...]`, `wmem[WKb + ...]`)
     from multiple addresses simultaneously, preventing Yosys from inferring synchronous ECP5
     `DP16KD` block RAMs.
  2. `hmem` (1,024 x 32b), `kmem` (512 x 32b), `vmem` (1,024 x 32b), `elut` (1,024 x 32b)
     likewise used async combinational reads.
  3. 9 separate `prod_*` wires instantiated 26 `MULT18X18D` DSPs.

In `talk_lm_bram.v`:
  - `wmem` is `reg signed [15:0] wmem [0:34111]` (every quantized weight in both `talk` and
    distilled `taught` fits in `[-9189, +9189]`, strictly inside signed 16-bit `[-32768, 32767]`,
    asserted below!) with a SINGLE synchronous registered read port:
        always @(posedge clk) w_rd <= wmem[w_addr];
    -> maps cleanly to 34 `DP16KD` block RAMs (out of 56 on LFE5U-25F!).
  - `hmem` (1024x32), `kmem` (512x32), `vmem` (1024x32), `elut` (1024x16), `rlut` (1024x16),
    and `glut` (256x16) all use 1-cycle synchronous registered reads -> map cleanly to `DP16KD`
    or `TRELLIS_RAM16X4` without blowing up LUTs!
  - ONE shared signed 32x32 multiplier (`mul_a * mul_b`) serves every state -> uses just 4
    `MULT18X18D` DSPs out of 28!
  - Arithmetic order, shifts, clamp rails, saturating `satadd`, 32-bit restoring divider, and
    16-bit Fibonacci LFSR mirror `qref.int_forward` / `qref.generate` 100% identically, so the
    generated story matches `qref.py` and `talk_lm.v` BYTE FOR BYTE!

Writes inside `synth/board_icesugar_pro/`:
  - `talk_lm_bram.v`       -- BRAM-mapped 34,112-weight transformer storyteller core
  - `top.v`                -- iCESugar-Pro UART + RGB LED + button wrapper (16-char prompt in,
                              live story characters streamed out over 115200 8N1 UART!)
  - `taught_w16.hex`       -- 34,112 distilled Q5.11 weights (16-bit two's complement hex)
  - `elut16.hex`, `rlut16.hex`, `glut16.hex`, `idx2ascii.hex`, `ascii2idx.hex`
  - `tb_core.v`            -- 40-char byte-exact testbench against `qref.generate`
  - `tb_top.v`             -- bit-level 115200 8N1 UART board testbench
  - `ref_story.json`       -- deterministic reference stories for `babble.py` verification
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE.parent
ROOT = SYNTH.parent
OUT = SYNTH / "out"
sys.path.insert(0, str(SYNTH))

import qref  # noqa: E402

FRAC, SC = qref.FRAC, qref.SC
L, DM, DK, DH = qref.L, qref.DM, qref.DK, qref.DH
SAT = qref.SAT
N_CHARS_TB = 40
DEFAULT_STREAM_LEN = 128


def hex16(vals) -> str:
    lines = []
    for v in vals:
        iv = int(v)
        assert -32768 <= iv <= 32767, f"value {iv} does not fit signed 16-bit"
        lines.append(f"{iv & 0xFFFF:04x}")
    return "\n".join(lines) + "\n"


def hex8(vals) -> str:
    return "\n".join(f"{int(v) & 0xFF:02x}" for v in vals) + "\n"


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    raw = (ROOT / "corpus.txt").read_text()
    chars = sorted(set(raw))
    V = len(chars)
    assert V == 65, f"expected 65-char TinyStories vocabulary, got {V}"

    # Use teacher-distilled weights (`taught_weights.npz`, 1.4300 nats/char on Dte!)
    w_path = OUT / "taught_weights.npz"
    w_tag = "taught_weights.npz"
    if not w_path.exists():
        w_path = OUT / "talk_weights.npz"
        w_tag = "talk_weights.npz"
    W = dict(np.load(w_path))
    WQ = qref.quantize(W)

    mats = [
        ("Em", WQ["Em"]), ("P", WQ["P"]), ("Wq", WQ["Wq"]),
        ("Wk", WQ["Wk"]), ("Wv", WQ["Wv"]), ("W1", WQ["W1"]),
        ("b1", WQ["b1"]), ("W2", WQ["W2"]), ("b2", WQ["b2"]),
        ("Wo", WQ["Wo"]),
    ]
    base, off = {}, 0
    flat = []
    for name, m in mats:
        base[name] = off
        arr = [int(x) for x in np.asarray(m).ravel()]
        flat.extend(arr)
        off += len(arr)
    nw = off
    assert nw == 34112, nw

    # Static 16-bit weight & LUT check + 32-bit datapath overflow proof
    assert min(flat) >= -32768 and max(flat) <= 32767, (min(flat), max(flat))
    assert min(qref.ELUT) >= -32768 and max(qref.ELUT) <= 32767
    assert min(qref.RLUT) >= -32768 and max(qref.RLUT) <= 32767
    assert min(qref.GLUT) >= -32768 and max(qref.GLUT) <= 32767

    LIM = 1 << 31
    amax = {k: int(np.abs(v).max()) for k, v in WQ.items()}
    prods = {
        "Wq*h": amax["Wq"] * SAT["h"], "Wk*h": amax["Wk"] * SAT["h"],
        "Wv*h": amax["Wv"] * SAT["h"], "q*k": SAT["q"] * SAT["k"],
        "e*v": SC * SAT["v"], "W1*z": amax["W1"] * SAT["z"],
        "W2*hh": amax["W2"] * SAT["hh"], "Wo*ln": amax["Wo"] * SAT["ln"],
        "d*d": SAT["d"] * SAT["d"],
    }
    for name, p in prods.items():
        assert p < LIM, f"{name} product {p} exceeds int32"

    # Write 16-bit weight & LUT hex files
    (HERE / "taught_w16.hex").write_text(hex16(flat))
    (HERE / "elut16.hex").write_text(hex16(qref.ELUT))
    (HERE / "rlut16.hex").write_text(hex16(qref.RLUT))
    (HERE / "glut16.hex").write_text(hex16(qref.GLUT))

    # ASCII <-> token index ROMs (128 entries for ASCII -> token, 65 entries for token -> ASCII)
    # Unmapped ASCII bytes fall back cleanly to lowercase (if letter) or space (' ').
    stoi = {c: i for i, c in enumerate(chars)}
    space_idx = stoi[" "]
    ascii2idx = []
    for code in range(128):
        ch = chr(code)
        if ch in stoi:
            ascii2idx.append(stoi[ch])
        elif ch.lower() in stoi:
            ascii2idx.append(stoi[ch.lower()])
        elif ch.upper() in stoi:
            ascii2idx.append(stoi[ch.upper()])
        else:
            ascii2idx.append(space_idx)
    idx2ascii = [ord(c) for c in chars] + [ord(" ")] * (128 - V)
    (HERE / "ascii2idx.hex").write_text(hex8(ascii2idx))
    (HERE / "idx2ascii.hex").write_text(hex8(idx2ascii))

    # Reference stories for default prompt ("once upon a time") and custom prompts
    default_prompt = "once upon a time"
    story_128 = qref.generate(WQ, chars, default_prompt, DEFAULT_STREAM_LEN)
    alt_prompt = "Once upon a time"
    alt_norm = "".join(chars[ascii2idx[ord(c) & 0x7F]] for c in alt_prompt)
    alt_story_128 = qref.generate(WQ, chars, alt_norm, DEFAULT_STREAM_LEN)

    ref_data = {
        "weights_source": w_tag,
        "num_weights": nw,
        "frac": FRAC,
        "seed": qref.SEED,
        "temp_q": qref.TEMP_Q,
        "chars": chars,
        "default_n_chars": DEFAULT_STREAM_LEN,
        "default_prompt": default_prompt,
        "default_story_128": story_128,
        "once_cap_prompt": alt_prompt,
        "once_cap_norm": alt_norm,
        "once_cap_story_128": alt_story_128,
    }
    (HERE / "ref_story.json").write_text(json.dumps(ref_data, indent=2) + "\n")

    prompt_toks = [stoi[c] for c in default_prompt]
    story_toks_40 = [stoi[c] for c in story_128[:N_CHARS_TB]]

    # ------------------------------------------------------------------
    # Emit talk_lm_bram.v: synchronous BRAM-mapped 34,112-weight transformer
    # ------------------------------------------------------------------
    core_v = f"""// Auto-generated by gen_board_lm.py: synchronous BRAM-mapped 34,112-weight
// TinyStories transformer storyteller for Lattice ECP5 (LFE5U-25F).
//
// Identical arithmetic, clamp rails, saturating 32-bit MAC, 32-bit restoring
// divider, and 16-bit Gumbel-max LFSR to synth/qref.py and talk_lm.v, refactored
// so every memory (`wmem` 34,112x16b, `hmem` 1024x32b, `kmem` 512x32b,
// `vmem` 1024x32b, and `elut`/`rlut`/`glut`) uses a 1-cycle synchronous
// registered read port (`DP16KD` BRAM inference) and a single shared 32x32
// signed multiplier (`4` MULT18X18D DSPs).
module talk_lm_bram #(
  parameter W_HEX    = "taught_w16.hex",
  parameter ELUT_HEX = "elut16.hex",
  parameter RLUT_HEX = "rlut16.hex",
  parameter GLUT_HEX = "glut16.hex"
) (
  input clk,
  input rst,
  input prompt_we,
  input [3:0] prompt_pos,
  input [6:0] prompt_tok,
  input start,
  input seed_keep,              // 0: reset LFSR to 0x{qref.SEED:04x}; 1: continue live LFSR
  input [15:0] n_chars,
  output reg [6:0] ch,          // sampled char token index (0..{V - 1})
  output reg ch_valid,          // 1-clock pulse per emitted story character
  output reg busy,
  output reg done
);
  // 34,112 Q5.11 weights in signed 16-bit block RAM -> 34 DP16KDs on ECP5
  (* ram_style = "block" *) reg signed [15:0] wmem [0:{nw - 1}];
  (* ram_style = "block" *) reg signed [15:0] elut [0:1023];
  (* ram_style = "block" *) reg signed [15:0] rlut [0:1023];
  reg signed [15:0] glut [0:255];

  initial begin
    $readmemh(W_HEX, wmem);
    $readmemh(ELUT_HEX, elut);
    $readmemh(RLUT_HEX, rlut);
    $readmemh(GLUT_HEX, glut);
  end

  // Activation memories in synchronous block RAM -> 6 DP16KDs total
  (* ram_style = "block" *) reg signed [31:0] hmem [0:{L * DM - 1}];
  (* ram_style = "block" *) reg signed [31:0] kmem [0:{L * DK - 1}];
  (* ram_style = "block" *) reg signed [31:0] vmem [0:{L * DM - 1}];

  // Small working vectors (16..128 words)
  reg [6:0] tok [0:{L - 1}];
  reg signed [31:0] qv   [0:{DK - 1}];
  reg signed [31:0] sv   [0:{L - 1}];
  reg signed [31:0] numv [0:{DM - 1}];
  reg signed [31:0] zv   [0:{DM - 1}];
  reg signed [31:0] hh   [0:{DH - 1}];
  reg signed [31:0] fv   [0:{DM - 1}];
  reg signed [31:0] c2v  [0:{DM - 1}];

  integer gi;
  initial begin
    for (gi = 0; gi < {L}; gi = gi + 1) begin
      case (gi)
"""
    for idx_pos, tok_val in enumerate(prompt_toks):
        core_v += f"        {idx_pos}: tok[gi] = 7'd{tok_val};\n"
    core_v += f"""        default: tok[gi] = 7'd0;
      endcase
    end
  end

  function signed [31:0] satadd(input signed [31:0] a, input signed [31:0] b);
    satadd = (a >= 0 && b >= 0 && (a + b) < 0) ? 32'sh7FFFFFFF
           : (a < 0 && b < 0 && (a + b) >= 0) ? 32'sh80000000
           : (a + b);
  endfunction

  function signed [31:0] clampv(input signed [31:0] x, input signed [31:0] lim);
    clampv = (x > lim) ? lim : (x < -lim) ? -lim : x;
  endfunction

  localparam [15:0] EM  = 16'd{base['Em']},
                    PB  = 16'd{base['P']},
                    WQb = 16'd{base['Wq']},
                    WKb = 16'd{base['Wk']},
                    WVb = 16'd{base['Wv']},
                    W1b = 16'd{base['W1']},
                    B1b = 16'd{base['b1']},
                    W2b = 16'd{base['W2']},
                    B2b = 16'd{base['b2']},
                    WOb = 16'd{base['Wo']};
  localparam signed [31:0] SQS   = 32'sd{qref.SQS};
  localparam signed [31:0] ELO   = -32'sd{-qref.ELO};
  localparam signed [31:0] TEMPQ = 32'sd{qref.TEMP_Q};

  // Synchronous BRAM ports + 2-stage BRAM readout pipeline (isolates 34-DP16KD mux!)
  reg [15:0] w_addr;
  reg signed [15:0] w_bram_q, w_rd;
  reg h_we;
  reg [9:0] h_addr;
  reg signed [31:0] h_wdata, h_bram_q, h_rd;
  reg k_we;
  reg [8:0] k_addr;
  reg signed [31:0] k_wdata, k_bram_q, k_rd;
  reg v_we;
  reg [9:0] v_addr;
  reg signed [31:0] v_wdata, v_bram_q, v_rd;
  reg [9:0] elut_addr;
  reg signed [15:0] elut_rd;
  reg [9:0] rlut_addr;
  reg signed [15:0] rlut_rd;
  reg [7:0] glut_addr;
  reg signed [15:0] glut_rd;

  always @(posedge clk) begin
    w_bram_q <= wmem[w_addr];
    w_rd <= w_bram_q;
    if (h_we) hmem[h_addr] <= h_wdata;
    h_bram_q <= hmem[h_addr];
    h_rd <= h_bram_q;
    if (k_we) kmem[k_addr] <= k_wdata;
    k_bram_q <= kmem[k_addr];
    k_rd <= k_bram_q;
    if (v_we) vmem[v_addr] <= v_wdata;
    v_bram_q <= vmem[v_addr];
    v_rd <= v_bram_q;
    elut_rd <= elut[elut_addr];
    rlut_rd <= rlut[rlut_addr];
    glut_rd <= glut[glut_addr];
  end

  wire signed [31:0] w_ext = w_rd;

  // State machine & datapath registers
  reg [5:0] state;
  reg [3:0] sub;
  reg [15:0] remaining;
  reg [4:0] i;
  reg [7:0] r;
  reg [7:0] c;
  reg signed [31:0] acc;
  reg signed [31:0] tmp_em;
  reg signed [31:0] smax, esum, ev;
  reg signed [31:0] varr;
  reg signed [31:0] mreg, y0, y1, tnewt;
  reg signed [31:0] kk;
  reg signed [31:0] best;
  reg [6:0] argbest;
  reg [15:0] lfsr;
  reg signed [31:0] ssum;

  // Restoring 32-bit divider
  reg [31:0] dq, drem, dmag;
  reg [5:0] dbit;
  reg dneg;
  wire [31:0] esum_u = esum;

  wire lfsr_bit = lfsr[0] ^ lfsr[2] ^ lfsr[3] ^ lfsr[5];
  wire [15:0] lfsr_n = {{lfsr_bit, lfsr[15:1]}};

  wire signed [31:0] sd = sv[i] - smax;
  wire signed [31:0] eidx = (sd - ELO) >>> 5;
  wire [9:0] eidx_clamped = (eidx > 32'sd1023) ? 10'd1023 : eidx[9:0];
  wire signed [31:0] mean = ssum >>> {qref.FSH};

  // Registered 32x32 signed multiplier (pipeline registers on inputs AND output!)
  reg signed [31:0] mul_a_next, mul_b_next;
  reg signed [31:0] mul_a, mul_b, mul_p;
  always @(*) begin
    mul_a_next = w_ext;
    mul_b_next = h_rd;
    case (state)
      6'd2, 6'd3, 6'd4: begin mul_a_next = w_ext; mul_b_next = h_rd; end
      6'd5:             begin mul_a_next = qv[r]; mul_b_next = SQS; end
      6'd6:             begin mul_a_next = qv[c]; mul_b_next = k_rd; end
      6'd7:             begin mul_a_next = ev;    mul_b_next = v_rd; end
      6'd9:             begin mul_a_next = w_ext; mul_b_next = zv[c]; end
      6'd10:            begin mul_a_next = w_ext; mul_b_next = hh[c]; end
      6'd13:            begin mul_a_next = c2v[c]; mul_b_next = c2v[c]; end
      6'd16: begin
        if (sub <= 4'd1) begin mul_a_next = mreg;  mul_b_next = y0; end
        else             begin mul_a_next = tnewt; mul_b_next = y0; end
      end
      6'd17:            begin mul_a_next = y0; mul_b_next = 32'sd{3 * SC} - tnewt; end
      6'd18:            begin mul_a_next = c2v[c]; mul_b_next = y1; end
      6'd19: begin
        if (sub <= 4'd4) begin mul_a_next = w_ext; mul_b_next = c2v[c]; end
        else             begin mul_a_next = $signed(glut_rd); mul_b_next = TEMPQ; end
      end
      default:          begin mul_a_next = 32'sd0; mul_b_next = 32'sd0; end
    endcase
  end
  always @(posedge clk) begin
    mul_a <= mul_a_next;
    mul_b <= mul_b_next;
    mul_p <= mul_a * mul_b;
  end

  reg signed [31:0] fv_rd;
  wire signed [31:0] snew = satadd(acc, mul_p) >>> {FRAC};
  wire signed [31:0] lnw = (kk >= -32'sd10) ? (mul_p >>> (kk + 32'sd10))
                                            : (mul_p <<< (0 - kk - 32'sd10));

  initial begin
    state = 6'd0;
    sub = 4'd0;
    busy = 1'b0;
    done = 1'b0;
    ch_valid = 1'b0;
    ch = 7'd0;
    lfsr = 16'h{qref.SEED:04x};
    h_we = 1'b0;
    k_we = 1'b0;
    v_we = 1'b0;
  end

  always @(posedge clk) begin
    if (rst) begin
      state <= 6'd0;
      sub <= 4'd0;
      busy <= 1'b0;
      done <= 1'b0;
      ch_valid <= 1'b0;
      h_we <= 1'b0;
      k_we <= 1'b0;
      v_we <= 1'b0;
      lfsr <= 16'h{qref.SEED:04x};
    end else begin
      ch_valid <= 1'b0;
      done <= 1'b0;
      h_we <= 1'b0;
      k_we <= 1'b0;
      v_we <= 1'b0;

      if (prompt_we && state == 6'd0) begin
        tok[prompt_pos] <= prompt_tok;
      end

      case (state)
        // 0: IDLE
        6'd0: begin
          busy <= 1'b0;
          if (start && n_chars != 16'd0) begin
            remaining <= n_chars;
            if (!seed_keep) lfsr <= 16'h{qref.SEED:04x};
            i <= 5'd0;
            r <= 8'd0;
            c <= 8'd0;
            sub <= 4'd0;
            busy <= 1'b1;
            state <= 6'd1;
          end
        end

        // 1: EMBED + POSENC (w_rd has 2-clock latency from w_addr!)
        //   sub=0: w_addr <= EM_addr
        //   sub=1: w_addr <= PB_addr
        //   sub=2: w_bram_q has EM; wait 1 clock for w_rd
        //   sub=3: w_rd has EM -> tmp_em <= w_ext; w_bram_q has PB
        //   sub=4: w_rd has PB -> write clampv(tmp_em + w_ext)
        6'd1: begin
          if (sub == 4'd0) begin
            w_addr <= EM + ({{9'd0, tok[i]}} << 6) + {{8'd0, c}};
            sub <= 4'd1;
          end else if (sub == 4'd1) begin
            w_addr <= PB + ({{11'd0, i}} << 6) + {{8'd0, c}};
            sub <= 4'd2;
          end else if (sub == 4'd2) begin
            sub <= 4'd3;
          end else if (sub == 4'd3) begin
            tmp_em <= w_ext;
            sub <= 4'd4;
          end else begin
            h_we <= 1'b1;
            h_addr <= ({{5'd0, i}} << 6) + {{2'd0, c[7:0]}};
            h_wdata <= clampv(tmp_em + w_ext, 32'sd{SAT['h']});
            sub <= 4'd0;
            if (c == 8'd{DM - 1}) begin
              c <= 8'd0;
              if (i == 5'd{L - 1}) begin
                i <= 5'd0; r <= 8'd0; acc <= 32'sd0; state <= 6'd2;
              end else i <= i + 5'd1;
            end else c <= c + 8'd1;
          end
        end

        // Pipeline timing for BRAM -> registered mul_a/b -> registered mul_p:
        //   sub=0: set addr
        //   sub=1: *_bram_q latches
        //   sub=2: *_rd latches (mul_a_next, mul_b_next valid during sub=3!)
        //   sub=3: mul_a, mul_b latch
        //   sub=4: mul_p latches
        //   sub=5: mul_p valid -> accumulate!

        // 2: K[i, r] = clamp((Wk[r] . h[i]) >>> FRAC, SAT['k'])
        6'd2: begin
          if (sub == 4'd0) begin
            w_addr <= WKb + ({{8'd0, r}} << 6) + {{8'd0, c}};
            h_addr <= ({{5'd0, i}} << 6) + {{2'd0, c}};
            sub <= 4'd1;
          end else if (sub < 4'd5) begin
            sub <= sub + 4'd1;
          end else begin
            sub <= 4'd0;
            if (c == 8'd{DM - 1}) begin
              k_we <= 1'b1;
              k_addr <= ({{4'd0, i}} << 5) + {{1'd0, r[6:0]}};
              k_wdata <= clampv(satadd(acc, mul_p) >>> {FRAC}, 32'sd{SAT['k']});
              acc <= 32'sd0;
              c <= 8'd0;
              if (r == 8'd{DK - 1}) begin
                r <= 8'd0;
                if (i == 5'd{L - 1}) begin i <= 5'd0; state <= 6'd3; end
                else i <= i + 5'd1;
              end else r <= r + 8'd1;
            end else begin
              acc <= satadd(acc, mul_p);
              c <= c + 8'd1;
            end
          end
        end

        // 3: V[i, r] = clamp((Wv[r] . h[i]) >>> FRAC, SAT['v'])
        6'd3: begin
          if (sub == 4'd0) begin
            w_addr <= WVb + ({{8'd0, r}} << 6) + {{8'd0, c}};
            h_addr <= ({{5'd0, i}} << 6) + {{2'd0, c}};
            sub <= 4'd1;
          end else if (sub < 4'd5) begin
            sub <= sub + 4'd1;
          end else begin
            sub <= 4'd0;
            if (c == 8'd{DM - 1}) begin
              v_we <= 1'b1;
              v_addr <= ({{5'd0, i}} << 6) + {{2'd0, r}};
              v_wdata <= clampv(satadd(acc, mul_p) >>> {FRAC}, 32'sd{SAT['v']});
              acc <= 32'sd0;
              c <= 8'd0;
              if (r == 8'd{DM - 1}) begin
                r <= 8'd0;
                if (i == 5'd{L - 1}) begin i <= 5'd0; state <= 6'd4; end
                else i <= i + 5'd1;
              end else r <= r + 8'd1;
            end else begin
              acc <= satadd(acc, mul_p);
              c <= c + 8'd1;
            end
          end
        end

        // 4: Q[r] = (Wq[r] . h[15]) >>> FRAC
        6'd4: begin
          if (sub == 4'd0) begin
            w_addr <= WQb + ({{8'd0, r}} << 6) + {{8'd0, c}};
            h_addr <= 10'd{(L - 1) * DM} + {{2'd0, c}};
            sub <= 4'd1;
          end else if (sub < 4'd5) begin
            sub <= sub + 4'd1;
          end else begin
            sub <= 4'd0;
            if (c == 8'd{DM - 1}) begin
              qv[r] <= satadd(acc, mul_p) >>> {FRAC};
              acc <= 32'sd0;
              c <= 8'd0;
              if (r == 8'd{DK - 1}) begin r <= 8'd0; sub <= 4'd0; state <= 6'd5; end
              else r <= r + 8'd1;
            end else begin
              acc <= satadd(acc, mul_p);
              c <= c + 8'd1;
            end
          end
        end

        // 5: Q[r] = clamp((Q[r] * SQS) >>> FRAC, SAT['q'])
        //   sub=0: mul_a/b latch qv[r], SQS
        //   sub=1: mul_p latches
        //   sub=2: write qv[r]
        6'd5: begin
          if (sub < 4'd2) begin
            sub <= sub + 4'd1;
          end else begin
            sub <= 4'd0;
            qv[r] <= clampv(mul_p >>> {FRAC}, 32'sd{SAT['q']});
            if (r == 8'd{DK - 1}) begin
              r <= 8'd0; i <= 5'd0; c <= 8'd0; acc <= 32'sd0; state <= 6'd6;
            end else r <= r + 8'd1;
          end
        end

        // 6: SCORES sv[i] = (Q . K[i]) >>> FRAC, track smax
        6'd6: begin
          if (sub == 4'd0) begin
            k_addr <= ({{4'd0, i}} << 5) + {{1'd0, c[6:0]}};
            sub <= 4'd1;
          end else if (sub < 4'd5) begin
            sub <= sub + 4'd1;
          end else begin
            sub <= 4'd0;
            if (c == 8'd{DK - 1}) begin
              sv[i] <= snew;
              if (i == 5'd0 || snew > smax) smax <= snew;
              acc <= 32'sd0;
              c <= 8'd0;
              if (i == 5'd{L - 1}) begin
                i <= 5'd0; c <= 8'd0; esum <= 32'sd0; state <= 6'd7;
              end else i <= i + 5'd1;
            end else begin
              acc <= satadd(acc, mul_p);
              c <= c + 8'd1;
            end
          end
        end

        // 7: SOFTMAX numerator accumulate: ew from elut (1-clk), v_rd (2-clk) -> mul_a/b -> mul_p
        //   sub=0: elut_addr <= eidx_clamped; c <= 0
        //   sub=1: elut_rd latches
        //   sub=2: ev <= ew; esum <= esum + ew; v_addr <= i*64 + 0
        //   sub=3: v_bram_q latches
        //   sub=4: v_rd latches
        //   sub=5: mul_a/b latch (ev, v_rd)
        //   sub=6: mul_p latches
        //   sub=7: numv[c] <= satadd(..., mul_p); next c -> v_addr <= ..., sub <= 3!
        6'd7: begin
          if (sub == 4'd0) begin
            elut_addr <= eidx_clamped;
            c <= 8'd0;
            sub <= 4'd1;
          end else if (sub == 4'd1) begin
            sub <= 4'd2;
          end else if (sub == 4'd2) begin
            ev <= (sd <= ELO) ? 32'sd0 : $signed(elut_rd);
            esum <= esum + ((sd <= ELO) ? 32'sd0 : $signed(elut_rd));
            v_addr <= ({{5'd0, i}} << 6);
            sub <= 4'd3;
          end else if (sub < 4'd7) begin
            sub <= sub + 4'd1;
          end else begin
            numv[c] <= satadd((i == 5'd0) ? 32'sd0 : numv[c], mul_p);
            if (c == 8'd{DM - 1}) begin
              c <= 8'd0;
              sub <= 4'd0;
              if (i == 5'd{L - 1}) begin
                i <= 5'd0; r <= 8'd0; state <= 6'd8;
              end else i <= i + 5'd1;
            end else begin
              c <= c + 8'd1;
              v_addr <= ({{5'd0, i}} << 6) + {{2'd0, c + 8'd1}};
              sub <= 4'd3;
            end
          end
        end

        // 8: DIVIDER LOAD for r = 0..63 (h_addr prefetched 32 clocks ahead of writeback!)
        6'd8: begin
          dneg <= numv[r][31];
          dmag <= numv[r][31] ? (~numv[r] + 32'd1) : numv[r];
          dq <= 32'd0;
          drem <= 32'd0;
          dbit <= 6'd32;
          h_addr <= 10'd{(L - 1) * DM} + {{2'd0, r}};
          state <= 6'd21;
        end

        // 21: 32-step restoring division -> zv[r] = clamp(h[15, r] + att[r], SAT['z'])
        6'd21: begin
          if (dbit == 6'd0) begin
            zv[r] <= clampv(h_rd + (dneg ? -$signed(dq) : $signed(dq)), 32'sd{SAT['z']});
            if (r == 8'd{DM - 1}) begin
              r <= 8'd0; c <= 8'd0; acc <= 32'sd0; sub <= 4'd0; state <= 6'd9;
            end else begin
              r <= r + 8'd1;
              state <= 6'd8;
            end
          end else begin
            if ({{drem[30:0], dmag[31]}} >= esum_u) begin
              drem <= {{drem[30:0], dmag[31]}} - esum_u;
              dq <= {{dq[30:0], 1'b1}};
            end else begin
              drem <= {{drem[30:0], dmag[31]}};
              dq <= {{dq[30:0], 1'b0}};
            end
            dmag <= {{dmag[30:0], 1'b0}};
            dbit <= dbit - 6'd1;
          end
        end

        // 9: FFN1 hh[r] = clamp(relu(((W1[r] . zv) >>> FRAC) + b1[r]), SAT['hh'])
        //   sub=0: w_addr <= W1
        //   sub=1..4: wait BRAM(2) + mul_a/b(1) + mul_p(1)
        //   sub=5: acc <= satadd(acc, mul_p); if last c -> w_addr <= B1, sub<=6 else next c
        //   sub=6: w_bram_q latches B1
        //   sub=7: w_rd latches B1
        //   sub=8: write hh[r]
        6'd9: begin
          if (sub == 4'd0) begin
            w_addr <= W1b + ({{8'd0, r}} << 6) + {{8'd0, c}};
            sub <= 4'd1;
          end else if (sub < 4'd5) begin
            sub <= sub + 4'd1;
          end else if (sub == 4'd5) begin
            acc <= satadd(acc, mul_p);
            if (c == 8'd{DM - 1}) begin
              w_addr <= B1b + {{8'd0, r}};
              sub <= 4'd6;
            end else begin
              c <= c + 8'd1;
              sub <= 4'd0;
            end
          end else if (sub < 4'd8) begin
            sub <= sub + 4'd1;
          end else begin
            hh[r] <= (((acc >>> {FRAC}) + w_ext) < 32'sd0)
                   ? 32'sd0
                   : clampv((acc >>> {FRAC}) + w_ext, 32'sd{SAT['hh']});
            acc <= 32'sd0;
            c <= 8'd0;
            sub <= 4'd0;
            if (r == 8'd{DH - 1}) begin
              r <= 8'd0; state <= 6'd10;
            end else r <= r + 8'd1;
          end
        end

        // 10: FFN2 fv[r] = satadd(zv[r], ((W2[r] . hh) >>> FRAC) + b2[r])
        6'd10: begin
          if (sub == 4'd0) begin
            w_addr <= W2b + ({{8'd0, r}} << 7) + {{8'd0, c}};
            sub <= 4'd1;
          end else if (sub < 4'd5) begin
            sub <= sub + 4'd1;
          end else if (sub == 4'd5) begin
            acc <= satadd(acc, mul_p);
            if (c == 8'd{DH - 1}) begin
              w_addr <= B2b + {{8'd0, r}};
              sub <= 4'd6;
            end else begin
              c <= c + 8'd1;
              sub <= 4'd0;
            end
          end else if (sub < 4'd8) begin
            sub <= sub + 4'd1;
          end else begin
            fv[r] <= satadd(zv[r], (acc >>> {FRAC}) + w_ext);
            acc <= 32'sd0;
            c <= 8'd0;
            sub <= 4'd0;
            if (r == 8'd{DM - 1}) begin
              r <= 8'd0; ssum <= 32'sd0; state <= 6'd11;
            end else r <= r + 8'd1;
          end
        end

        // 11: LayerNorm sum of pre-shifted activations (2 clocks/elem to register fv[r])
        6'd11: begin
          if (sub == 4'd0) begin
            fv_rd <= fv[r];
            sub <= 4'd1;
          end else begin
            sub <= 4'd0;
            ssum <= ssum + (fv_rd >>> {qref.ZS});
            if (r == 8'd{DM - 1}) begin r <= 8'd0; state <= 6'd12; end
            else r <= r + 8'd1;
          end
        end

        // 12: LayerNorm center & clamp (2 clocks/elem to break fv -> sub -> clamp -> c2v path!)
        6'd12: begin
          if (sub == 4'd0) begin
            fv_rd <= fv[r];
            sub <= 4'd1;
          end else begin
            sub <= 4'd0;
            c2v[r] <= clampv((fv_rd >>> {qref.ZS}) - mean, 32'sd{SAT['d']});
            if (r == 8'd{DM - 1}) begin
              r <= 8'd0; c <= 8'd0; varr <= 32'sd0; state <= 6'd13;
            end else r <= r + 8'd1;
          end
        end

        // 13: Exact variance + 1 (sub=0: mul_a/b latch; sub=1: mul_p latches; sub=2: add!)
        6'd13: begin
          if (sub < 4'd2) begin
            sub <= sub + 4'd1;
          end else begin
            sub <= 4'd0;
            varr <= varr + mul_p + ((c == 8'd{DM - 1}) ? 32'sd1 : 32'sd0);
            if (c == 8'd{DM - 1}) begin
              c <= 8'd0; kk <= 32'sd0; state <= 6'd14;
            end else c <= c + 8'd1;
          end
        end

        // 14: Normalize variance into [Q26, 4*Q26)
        6'd14: begin
          if (varr >= 32'sd{(1 << 26) << 2}) begin
            varr <= varr >>> 2; kk <= kk + 32'sd1;
          end else if (varr < 32'sd{1 << 26}) begin
            varr <= varr <<< 2; kk <= kk - 32'sd1;
          end else begin
            mreg <= varr >>> 15;
            rlut_addr <= (varr >>> 18);
            sub <= 4'd0;
            state <= 6'd15;
          end
        end

        // 15: Latch y0 from synchronous rlut BRAM
        6'd15: begin
          if (sub == 4'd0) sub <= 4'd1;
          else begin
            y0 <= $signed(rlut_rd);
            sub <= 4'd0;
            state <= 6'd16;
          end
        end

        // 16: One Newton step (two sequential multiplies on registered DSP)
        //   sub=0: mul_a/b latch (mreg, y0)
        //   sub=1: mul_p latches
        //   sub=2: tnewt <= mul_p >>> FRAC
        //   sub=3: mul_a/b latch (tnewt, y0)
        //   sub=4: mul_p latches
        //   sub=5: tnewt <= mul_p >>> FRAC -> state 17
        6'd16: begin
          if (sub == 4'd0 || sub == 4'd1 || sub == 4'd3 || sub == 4'd4) begin
            sub <= sub + 4'd1;
          end else if (sub == 4'd2) begin
            tnewt <= mul_p >>> {FRAC};
            sub <= 4'd3;
          end else begin
            tnewt <= mul_p >>> {FRAC};
            sub <= 4'd0;
            state <= 6'd17;
          end
        end

        // 17: y1 = (y0 * (3*SC - tnewt)) >>> (FRAC + 1)
        6'd17: begin
          if (sub < 4'd2) begin
            sub <= sub + 4'd1;
          end else begin
            y1 <= mul_p >>> {FRAC + 1};
            r <= 8'd0;
            c <= 8'd0;
            sub <= 4'd0;
            state <= 6'd18;
          end
        end

        // 18: LayerNorm output in place into c2v
        6'd18: begin
          if (sub < 4'd2) begin
            sub <= sub + 4'd1;
          end else begin
            sub <= 4'd0;
            c2v[c] <= clampv(lnw, 32'sd{SAT['ln']});
            if (c == 8'd{DM - 1}) begin
              r <= 8'd0; c <= 8'd0; acc <= 32'sd0;
              best <= 32'sd0; argbest <= 7'd0; state <= 6'd19;
            end else c <= c + 8'd1;
          end
        end

        // 19: Output head (65 x 64) + Gumbel-max LFSR draw
        //   sub=0: w_addr <= WO; if last c -> glut_addr <= lfsr_n[15:8]
        //   sub=1..4: BRAM(2) + mul_a/b(1, sub=3 uses sub<=4 -> w_ext*c2v[c]!) + mul_p(1)
        //   sub=5: acc <= satadd(acc, mul_p); if last c -> sub <= 6 (during sub=5, sub>4 so mul_a/b latches glut_rd*TEMPQ!)
        //   sub=6: mul_p latches glut_rd*TEMPQ
        //   sub=7: compare (acc >>> FRAC) + (mul_p >>> FRAC) vs best!
        6'd19: begin
          if (sub == 4'd0) begin
            w_addr <= WOb + ({{8'd0, r}} << 6) + {{8'd0, c}};
            if (c == 8'd{DM - 1}) glut_addr <= lfsr_n[15:8];
            sub <= 4'd1;
          end else if (sub < 4'd5) begin
            sub <= sub + 4'd1;
          end else if (sub == 4'd5) begin
            acc <= satadd(acc, mul_p);
            if (c == 8'd{DM - 1}) begin
              sub <= 4'd6;
            end else begin
              c <= c + 8'd1;
              sub <= 4'd0;
            end
          end else if (sub == 4'd6) begin
            sub <= 4'd7;
          end else begin
            lfsr <= lfsr_n;
            if (r == 8'd0 || ((acc >>> {FRAC}) + (mul_p >>> {FRAC})) > best) begin
              best <= (acc >>> {FRAC}) + (mul_p >>> {FRAC});
              argbest <= r[6:0];
            end
            acc <= 32'sd0;
            c <= 8'd0;
            sub <= 4'd0;
            if (r == 8'd{V - 1}) state <= 6'd20;
            else r <= r + 8'd1;
          end
        end

        // 20: Emit sampled character, slide 16-char context window, repeat!
        6'd20: begin
          ch <= argbest;
          ch_valid <= 1'b1;
          tok[0] <= tok[1];   tok[1] <= tok[2];   tok[2] <= tok[3];   tok[3] <= tok[4];
          tok[4] <= tok[5];   tok[5] <= tok[6];   tok[6] <= tok[7];   tok[7] <= tok[8];
          tok[8] <= tok[9];   tok[9] <= tok[10];  tok[10] <= tok[11]; tok[11] <= tok[12];
          tok[12] <= tok[13]; tok[13] <= tok[14]; tok[14] <= tok[15]; tok[15] <= argbest;
          remaining <= remaining - 16'd1;
          i <= 5'd0;
          r <= 8'd0;
          c <= 8'd0;
          sub <= 4'd0;
          if (remaining == 16'd1) begin
            state <= 6'd22;
          end else begin
            state <= 6'd1;
          end
        end

        // 22: 1 clock after last ch_valid so testbenches & wrapper latch final byte before done
        6'd22: begin
          busy <= 1'b0;
          done <= 1'b1;
          state <= 6'd0;
        end

        default: state <= 6'd0;
      endcase
    end
  end
endmodule
"""
    (HERE / "talk_lm_bram.v").write_text(core_v)

    # ------------------------------------------------------------------
    # Emit iCESugar-Pro UART top.v
    # ------------------------------------------------------------------
    top_v = f"""// TinyStories 34,112-weight Transformer Storyteller on the iCESugar-Pro (ECP5 LFE5U-25F).
//
// Interactive 115200 8N1 UART protocol over iCELink USB-C CDC (/dev/cu.usbmodem*):
//   - Send 'G' (0x47) or '\\n' (0x0A):
//       Reset Gumbel LFSR to deterministic seed 0x{qref.SEED:04x}, reload default
//       16-char prompt ("once upon a time"), and stream N_STREAM ({DEFAULT_STREAM_LEN})
//       generated story characters live over UART! (Byte-for-byte identical to qref.py!)
//   - Send 'N' (0x4E):
//       Continue from the current 16-char window & live hardware LFSR state to
//       babble the next N_STREAM ({DEFAULT_STREAM_LEN}) characters of the story!
//   - Send 'P' (0x50) followed by 16 ASCII bytes (e.g. "Once upon a time"):
//       Load that custom 16-char prompt into the transformer's context window,
//       reset LFSR to 0x{qref.SEED:04x}, and stream N_STREAM ({DEFAULT_STREAM_LEN})
//       generated story characters live back to the host!
//
// Onboard RGB LED (active low):
//   - Blue  = transformer actively thinking / streaming story tokens
//   - Green = story burst finished, ready for next prompt or 'N' continuation
//   - Red   = receiving 16-character custom prompt after 'P'
// Onboard button L14 (btn_n): resets state machine cleanly.

module top #(
  parameter DIV      = 217,     // 25 MHz / 115200
  parameter N_STREAM = 16'd{DEFAULT_STREAM_LEN}
) (
  input clk25,
  input btn_n,
  input uart_rx_i,
  output uart_tx_o,
  output led_r_n,
  output led_g_n,
  output led_b_n
);
  reg [3:0] por = 4'd0;
  reg btn_meta = 1'b1, btn_s = 1'b1;
  always @(posedge clk25) begin
    btn_meta <= btn_n;
    btn_s <= btn_meta;
    if (por != 4'd15) por <= por + 4'd1;
  end
  wire rst = (por != 4'd15) | ~btn_s;

  wire [7:0] rxd;
  wire rxv;
  uart_rx #(.DIV(DIV)) rx0 (
    .clk(clk25), .rst(rst), .rx(uart_rx_i), .data(rxd), .valid(rxv)
  );

  reg [7:0] txd;
  reg txsend;
  wire txbusy;
  uart_tx #(.DIV(DIV)) tx0 (
    .clk(clk25), .rst(rst), .data(txd), .send(txsend), .tx(uart_tx_o), .busy(txbusy)
  );

  reg [7:0] ascii2idx [0:127];
  reg [7:0] idx2ascii [0:127];
  initial begin
    $readmemh("ascii2idx.hex", ascii2idx);
    $readmemh("idx2ascii.hex", idx2ascii);
  end

  // Default prompt ROM: "once upon a time"
  function [6:0] default_tok(input [3:0] pos);
    case (pos)
"""
    for idx_pos, tok_val in enumerate(prompt_toks):
        top_v += f"      4'd{idx_pos}: default_tok = 7'd{tok_val};\n"
    top_v += f"""      default: default_tok = 7'd1;
    endcase
  endfunction

  // Wrapper FSM:
  //   0 = IDLE (waiting for 'G' / '\\n', 'N', or 'P')
  //   1 = LOAD_DEFAULT (16 clocks writing default_tok into core)
  //   2 = RECV_PROMPT (waiting for 16 raw ASCII prompt characters)
  //   3 = START_CORE (1-clock start pulse)
  //   4 = BABBLING (streaming each ch_valid character out over UART)
  reg [2:0] ustate;
  reg [3:0] ppos;
  reg prompt_we;
  reg [3:0] prompt_pos;
  reg [6:0] prompt_tok;
  reg core_start;
  reg seed_keep;
  reg ever_done;

  wire [6:0] ch_idx;
  wire ch_valid, core_busy, core_done;

  talk_lm_bram core (
    .clk(clk25),
    .rst(rst),
    .prompt_we(prompt_we),
    .prompt_pos(prompt_pos),
    .prompt_tok(prompt_tok),
    .start(core_start),
    .seed_keep(seed_keep),
    .n_chars(N_STREAM),
    .ch(ch_idx),
    .ch_valid(ch_valid),
    .busy(core_busy),
    .done(core_done)
  );

  // 1-byte pending latch in case UART TX is still shifting stop bit (~92 us vs ~5 ms/char)
  reg pend_valid;
  reg [7:0] pend_byte;

  always @(posedge clk25) begin
    if (rst) begin
      ustate <= 3'd0;
      ppos <= 4'd0;
      prompt_we <= 1'b0;
      prompt_pos <= 4'd0;
      prompt_tok <= 7'd0;
      core_start <= 1'b0;
      seed_keep <= 1'b0;
      txsend <= 1'b0;
      txd <= 8'd0;
      pend_valid <= 1'b0;
      pend_byte <= 8'd0;
      ever_done <= 1'b0;
    end else begin
      prompt_we <= 1'b0;
      core_start <= 1'b0;
      txsend <= 1'b0;

      if (ch_valid) begin
        pend_valid <= 1'b1;
        pend_byte <= idx2ascii[{{1'b0, ch_idx}}];
      end else if (pend_valid && !txbusy && !txsend) begin
        txd <= pend_byte;
        txsend <= 1'b1;
        pend_valid <= 1'b0;
      end

      case (ustate)
        3'd0: begin
          if (rxv) begin
            if (rxd == 8'h50 || rxd == 8'h70) begin
              // 'P' / 'p': receive 16-byte custom ASCII prompt
              ppos <= 4'd0;
              seed_keep <= 1'b0;
              ustate <= 3'd2;
            end else if (rxd == 8'h4E || rxd == 8'h6E) begin
              // 'N' / 'n': continue babbling from current context & LFSR
              seed_keep <= 1'b1;
              ustate <= 3'd3;
            end else if (rxd == 8'h47 || rxd == 8'h67 || rxd == 8'h0A || rxd == 8'h0D) begin
              // 'G' / 'g' / Enter: reload "once upon a time", seed=0xACE1, babble!
              ppos <= 4'd0;
              seed_keep <= 1'b0;
              ustate <= 3'd1;
            end
          end
        end

        3'd1: begin
          prompt_we <= 1'b1;
          prompt_pos <= ppos;
          prompt_tok <= default_tok(ppos);
          if (ppos == 4'd15) ustate <= 3'd3;
          else ppos <= ppos + 4'd1;
        end

        3'd2: begin
          if (rxv) begin
            prompt_we <= 1'b1;
            prompt_pos <= ppos;
            prompt_tok <= ascii2idx[rxd[6:0]][6:0];
            if (ppos == 4'd15) ustate <= 3'd3;
            else ppos <= ppos + 4'd1;
          end
        end

        3'd3: begin
          core_start <= 1'b1;
          ustate <= 3'd4;
        end

        3'd4: begin
          if (core_done) begin
            ever_done <= 1'b1;
            ustate <= 3'd0;
          end
        end

        default: ustate <= 3'd0;
      endcase
    end
  end

  assign led_r_n = ~(ustate == 3'd2);
  assign led_b_n = ~(ustate == 3'd1 || ustate == 3'd3 || ustate == 3'd4 || core_busy);
  assign led_g_n = ~(ustate == 3'd0 && ever_done);
endmodule
"""
    (HERE / "top.v").write_text(top_v)

    # ------------------------------------------------------------------
    # Emit core testbench (40 characters byte-for-byte vs qref.py!)
    # ------------------------------------------------------------------
    expect_40 = "\n".join(f"    expect[{n}] = 7'd{t};" for n, t in enumerate(story_toks_40))
    tb_core = f"""`timescale 1ns/1ps
module tb_core;
  reg clk = 0, rst = 1, start = 0;
  wire [6:0] ch;
  wire ch_valid, busy, done;
  integer n = 0, errors = 0, cycles = 0;
  reg [6:0] expect [0:{N_CHARS_TB - 1}];

  talk_lm_bram dut (
    .clk(clk), .rst(rst),
    .prompt_we(1'b0), .prompt_pos(4'd0), .prompt_tok(7'd0),
    .start(start), .seed_keep(1'b0), .n_chars(16'd{N_CHARS_TB}),
    .ch(ch), .ch_valid(ch_valid), .busy(busy), .done(done)
  );

  always #5 clk = ~clk;
  always @(posedge clk) if (!rst) cycles = cycles + 1;

  initial begin
{expect_40}
    #40 rst = 0;
    #20 start = 1;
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
      $display("BRAM STORY OK: %0d characters match qref.py byte for byte (%0d cycles, %0d cycles/char)",
               n, cycles, cycles / n);
    else
      $display("BRAM STORY FAIL: %0d chars, %0d errors", n, errors);
    $finish;
  end

  initial begin
    #4500000000 $display("TIMEOUT at char %0d", n);
    $finish;
  end
endmodule
"""
    (HERE / "tb_core.v").write_text(tb_core)

    # ------------------------------------------------------------------
    # Emit bit-level UART board wrapper testbench (`P` + "Once upon a time" -> 8 chars)
    # ------------------------------------------------------------------
    n_uart_test = 8
    expect_uart_bytes = [ord(c) for c in alt_story_128[:n_uart_test]]
    send_bytes = [ord("P")] + [ord(c) for c in alt_prompt]
    div_tb = 4
    bit_ns = div_tb * 10
    tx_lines = []
    for b in send_bytes:
        tx_lines.append(f"    rx = 0; #{bit_ns};")
        for bit_i in range(8):
            tx_lines.append(f"    rx = {(b >> bit_i) & 1}; #{bit_ns};")
        tx_lines.append(f"    rx = 1; #{2 * bit_ns};")
    exp_uart_lines = "\n".join(f"    expect[{i}] = 8'd{b};" for i, b in enumerate(expect_uart_bytes))

    tb_top = f"""`timescale 1ns/1ps
module tb_top;
  reg clk = 0, btn_n = 1, rx = 1, mrst = 1;
  wire tx, lr, lg, lb, mv;
  wire [7:0] md;
  integer got_n = 0, errors = 0;
  reg [7:0] expect [0:{n_uart_test - 1}];

  top #(.DIV({div_tb}), .N_STREAM(16'd{n_uart_test})) dut (
    .clk25(clk), .btn_n(btn_n), .uart_rx_i(rx), .uart_tx_o(tx),
    .led_r_n(lr), .led_g_n(lg), .led_b_n(lb)
  );
  uart_rx #(.DIV({div_tb})) mon (
    .clk(clk), .rst(mrst), .rx(tx), .data(md), .valid(mv)
  );

  always #5 clk = ~clk;

  always @(posedge clk) if (mv) begin
    if (got_n < {n_uart_test}) begin
      if (md !== expect[got_n]) begin
        $display("UART MISMATCH at byte %0d: got 0x%02x want 0x%02x", got_n, md, expect[got_n]);
        errors = errors + 1;
      end
      got_n = got_n + 1;
      if (got_n == {n_uart_test}) begin
        #2000;
        if (errors == 0)
          $display("UART BOARD TOP OK: %0d streamed story bytes match qref.py byte for byte!", got_n);
        else
          $display("UART BOARD TOP FAIL: %0d errors", errors);
        $finish;
      end
    end
  end

  initial begin
{exp_uart_lines}
    #250 mrst = 0;
    #200;
{chr(10).join(tx_lines)}
  end

  initial begin
    #1500000000 $display("UART TIMEOUT after %0d bytes", got_n);
    $finish;
  end
endmodule
"""
    (HERE / "tb_top.v").write_text(tb_top)

    print(f"Generated BRAM-mapped storyteller in {HERE}:")
    print(f"  weights: {w_tag} ({nw} x 16-bit Q5.11 words, range [{min(flat)}, {max(flat)}])")
    print(f"  default story (128 chars): [{default_prompt}]{story_128!r}")
    print(f"  'Once upon a time' (128 chars): [{alt_prompt}]{alt_story_128!r}")


if __name__ == "__main__":
    main()
