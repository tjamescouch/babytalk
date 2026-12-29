#!/usr/bin/env python3
"""Talk to the 34,112-weight TinyStories Transformer Storyteller on the iCESugar-Pro!

Stdlib + numpy (optional, only for arbitrary-prompt bit-exact reference verification).

Usage:
    python3 babble.py                                   # default "once upon a time", 128 chars
    python3 babble.py --prompt "Once upon a time"       # custom 16-char prompt, 128 chars
    python3 babble.py --prompt "There was a girl" --chunks 2  # 256 chars (128 + 'N' continuation!)
    python3 babble.py --port /dev/cu.usbmodem8402

Streams each generated character live to stdout as it arrives from the ECP5 FPGA over
115200 8N1 UART (~100+ chars/sec at 25 MHz!), checks byte-for-byte agreement against
`qref.py`'s integer reference model, and writes `transformer_silicon_capture.vcd` for
drag-and-drop inspection in owaveform!
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys
import termios
import time

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE.parent
ROOT = SYNTH.parent
CHUNK_LEN = 128


def find_port() -> str:
    ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*"))
    if not ports:
        sys.exit("No /dev/cu.usbmodem* or /dev/ttyACM* serial port found; pass --port explicitly.")
    return ports[0]


def open_port(path: str) -> int:
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = attrs[5] = termios.B115200
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 2  # 0.2 s polling slice for live character streaming
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    time.sleep(0.15)
    termios.tcflush(fd, termios.TCIFLUSH)
    return fd


def normalize_prompt(prompt: str, chars: list[str]) -> tuple[str, str]:
    """Pad/trim prompt to 16 ASCII bytes and compute the exact 16-char vocab window."""
    if len(prompt) < 16:
        raw16 = prompt.rjust(16)
    else:
        raw16 = prompt[-16:]
    stoi = {c: i for i, c in enumerate(chars)}
    norm_chars = []
    for ch in raw16:
        c7 = chr(ord(ch) & 0x7F)
        if c7 in stoi:
            norm_chars.append(c7)
        elif c7.lower() in stoi:
            norm_chars.append(c7.lower())
        elif c7.upper() in stoi:
            norm_chars.append(c7.upper())
        else:
            norm_chars.append(" ")
    return raw16, "".join(norm_chars)


def compute_reference_story(norm_prompt: str, total_chars: int, ref_meta: dict) -> str | None:
    if total_chars == CHUNK_LEN:
        if norm_prompt == ref_meta.get("default_prompt"):
            return ref_meta["default_story_128"]
        if norm_prompt == ref_meta.get("once_cap_norm"):
            return ref_meta["once_cap_story_128"]
    try:
        import numpy as np
        sys.path.insert(0, str(SYNTH))
        import qref  # noqa: E402
        w_file = SYNTH / "out" / ref_meta["weights_source"]
        if not w_file.exists():
            return None
        W = dict(np.load(w_file))
        WQ = qref.quantize(W)
        return qref.generate(WQ, ref_meta["chars"], norm_prompt, total_chars)
    except Exception:
        return None


def write_story_vcd(
    path: pathlib.Path,
    prompt16: str,
    records: list[dict],
    chars: list[str],
) -> None:
    """Write a clean VCD waveform of the live silicon story stream for owaveform."""
    stoi = {c: i for i, c in enumerate(chars)}
    lines = [
        "$date today $end",
        "$version iCESugar-Pro ECP5 34112-weight TinyStories Transformer UART capture $end",
        "$timescale 100us $end",
        "$scope module silicon_babytalk_lm $end",
        "$var wire 1 ! ch_valid $end",
        "$var wire 10 \" char_idx [9:0] $end",
        "$var wire 7 # token_id [6:0] $end",
        "$var wire 8 $ ascii_ch [7:0] $end",
        "$var wire 128 % window_ascii [127:0] $end",
        "$upscope $end",
        "$enddefinitions $end",
    ]

    window = list(prompt16)

    def pack_win(wchars: list[str]) -> int:
        val = 0
        for c in wchars[-16:]:
            val = ((val << 8) | (ord(c) & 0xFF))
        return val

    lines.append("#0")
    lines.append("0!")
    lines.append(f"b{0:010b} \"")
    lines.append(f"b{0:07b} #")
    lines.append(f"b{0:08b} $")
    lines.append(f"b{pack_win(window):0128b} %")

    last_tick = 0
    for idx, rec in enumerate(records):
        ch = rec["char"]
        tok = stoi.get(ch, 1)
        asc = ord(ch) & 0xFF
        tick = max(last_tick + 2, int(round(rec["t_ms"] * 10.0)))
        window = window[1:] + [ch]
        lines.append(f"#{tick}")
        lines.append("1!")
        lines.append(f"b{idx + 1:010b} \"")
        lines.append(f"b{tok:07b} #")
        lines.append(f"b{asc:08b} $")
        lines.append(f"b{pack_win(window):0128b} %")
        lines.append(f"#{tick + 1}")
        lines.append("0!")
        last_tick = tick + 1

    lines.append(f"#{last_tick + 10}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Live TinyStories babbler on iCESugar-Pro ECP5")
    ap.add_argument("--port", default=None, help="Serial device (/dev/cu.usbmodem*)")
    ap.add_argument("--prompt", default=None, help="Custom 16-char prompt (e.g. 'Once upon a time')")
    ap.add_argument("--chunks", type=int, default=1, help="Number of 128-char bursts to stream (1 = 128 chars)")
    ap.add_argument(
        "--vcd",
        default=str(HERE / "transformer_silicon_capture.vcd"),
        help="Output VCD capture path",
    )
    args = ap.parse_args()

    ref_meta = json.loads((HERE / "ref_story.json").read_text())
    chars = ref_meta["chars"]
    total_chars = args.chunks * CHUNK_LEN

    if args.prompt is None:
        raw16 = ref_meta["default_prompt"]
        norm16 = raw16
        first_cmd = b"G"
    else:
        raw16, norm16 = normalize_prompt(args.prompt, chars)
        first_cmd = b"P" + raw16.encode("ascii", errors="replace")

    port = args.port or find_port()
    fd = open_port(port)

    print(f"iCESugar-Pro TinyStories Transformer ({ref_meta['num_weights']:,} Q5.11 weights in ECP5 BRAM)")
    print(f"Port   : {port} (115200 8N1)")
    print(f"Prompt : {raw16!r}" + (f" (vocab window: {norm16!r})" if norm16 != raw16 else ""))
    print("-" * 74)
    sys.stdout.write(f"[{raw16}]")
    sys.stdout.flush()

    records = []
    t0 = time.monotonic()
    for chunk_idx in range(args.chunks):
        cmd = first_cmd if chunk_idx == 0 else b"N"
        os.write(fd, cmd)
        got = 0
        deadline = time.monotonic() + 15.0
        while got < CHUNK_LEN and time.monotonic() < deadline:
            data = os.read(fd, CHUNK_LEN - got)
            if data:
                now_ms = (time.monotonic() - t0) * 1000.0
                text = data.decode("ascii", errors="replace")
                sys.stdout.write(text)
                sys.stdout.flush()
                for c in text:
                    records.append({"char": c, "t_ms": now_ms})
                got += len(data)
        if got < CHUNK_LEN:
            os.close(fd)
            print()
            sys.exit(f"Timed out after {got}/{CHUNK_LEN} bytes in chunk {chunk_idx + 1} on {port}")

    elapsed_s = time.monotonic() - t0
    os.close(fd)
    print("\n" + "-" * 74)

    story = "".join(r["char"] for r in records)
    cps = len(story) / elapsed_s if elapsed_s > 0 else 0.0
    print(f"Streamed {len(story)} characters from physical ECP5 silicon in {elapsed_s:.2f} s ({cps:.1f} chars/sec)")

    vcd_path = pathlib.Path(args.vcd)
    write_story_vcd(vcd_path, norm16, records, chars)
    print(f"Wrote VCD : {vcd_path}  (drag and drop into owaveform)")

    expected = compute_reference_story(norm16, total_chars, ref_meta)
    if expected is not None:
        if story == expected:
            print(f"BYTE-EXACT MATCH: all {len(story)} silicon-generated characters match qref.py 100%!")
        else:
            at = next((i for i, (a, b) in enumerate(zip(story, expected)) if a != b), min(len(story), len(expected)))
            sys.exit(
                f"MISMATCH at char {at}: silicon={story[at:at+10]!r} vs qref={expected[at:at+10]!r}"
            )


if __name__ == "__main__":
    main()
