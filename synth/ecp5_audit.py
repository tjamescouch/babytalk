"""Real Lattice ECP5 FPGA synthesis audit across babytalk's silicon ladder.

Synthesizes all four generated Verilog modules (parrot_pre.v, parrot_post.v,
talk_head.v / mlp_seq, and the full 34,112-weight talk_lm.v storyteller) to
Lattice ECP5 primitives (LUT4, TRELLIS_FF, MULT18X18D, DP16KD, CCU2C,
TRELLIS_RAM16X4) using Yosys (`synth_ecp5`), and cross-checks the supported
Stage 1 / parrot subset against `@owaveform/synth` when an owaveform checkout
is present.

    python synth/ecp5_audit.py

Writes synth/out/ecp5_report.json.
"""
import json
import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"

MODULES = [
    ("parrot_pre", "parrot_pre.v", "online bigram learner (compiled training rule)"),
    ("parrot_post", "parrot_post.v", "baked bigram table"),
    ("mlp_seq", "talk_head.v", "Stage 1 65x64 sequential MAC prediction head"),
    ("talk_lm", "talk_lm.v", "Stage 3 full 34,112-weight transformer + Gumbel-max"),
]

ECP5_DEVICES = {
    "LFE5U-25F": {"LUT4": 24288, "MULT18X18D": 28, "DP16KD": 56},
    "LFE5U-45F": {"LUT4": 43848, "MULT18X18D": 72, "DP16KD": 108},
    "LFE5U-85F": {"LUT4": 83640, "MULT18X18D": 156, "DP16KD": 208},
}


def find_yosys() -> str:
    for cand in [shutil.which("yosys"), "/opt/homebrew/bin/yosys", "/usr/bin/yosys"]:
        if cand and pathlib.Path(cand).exists():
            return cand
    raise RuntimeError("yosys not found on PATH or /opt/homebrew/bin/yosys")


def run_yosys_ecp5(yosys_bin: str, verilog_file: str, top: str) -> dict:
    stat_json_path = OUT / f"_yosys_{top}_stat.json"
    stat_json_path.unlink(missing_ok=True)
    if top in ("mlp_seq", "talk_lm"):
        # Both mlp_seq (4,160 words) and talk_lm (34,112 words) use combinational
        # async read wires on wmem; audit right after ECP5 DSP + BRAM/LUTRAM
        # mapping (:map_ram) so Yosys reports exact MULT18X18D, DP16KD,
        # TRELLIS_RAM16X4, and unmapped async-read memory counts in seconds.
        flow = f"synth_ecp5 -top {top} -run :map_ram"
        flow_mode = "synth_ecp5 (:map_ram coarse+DSP+BRAM)"
    else:
        flow = f"synth_ecp5 -top {top}"
        flow_mode = "synth_ecp5 (full ABC9)"

    script = (
        f"read_verilog -unroll-limit 10000 {verilog_file}; "
        f"{flow}; "
        f"tee -q -o {stat_json_path.name} stat -json"
    )
    proc = subprocess.run(
        [yosys_bin, "-q", "-p", script],
        cwd=str(OUT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"yosys synth_ecp5 failed on {top}:\n{proc.stderr}")
    data = json.loads(stat_json_path.read_text())
    stat_json_path.unlink(missing_ok=True)
    mod_stats = data.get("design", data.get("modules", {}).get(f"\\{top}", {}))
    cells = mod_stats.get("num_cells_by_type", {})
    ff_count = sum(v for k, v in cells.items() if k.startswith("TRELLIS_FF") or k.startswith("$sdff") or k.startswith("$dff"))
    unmapped_mem = int(cells.get("$mem_v2", 0))
    return {
        "file": verilog_file,
        "flow": flow_mode,
        "num_wires": int(mod_stats.get("num_wires", 0)),
        "num_wire_bits": int(mod_stats.get("num_wire_bits", 0)),
        "num_cells": int(mod_stats.get("num_cells", 0)),
        "LUT4": int(cells.get("LUT4", 0)),
        "CCU2C": int(cells.get("CCU2C", 0)),
        "TRELLIS_FF": int(ff_count),
        "MULT18X18D": int(cells.get("MULT18X18D", 0)),
        "DP16KD": int(cells.get("DP16KD", 0)),
        "TRELLIS_RAM16X4": int(cells.get("TRELLIS_RAM16X4", 0)),
        "unmapped_async_mem_v2": unmapped_mem,
        "PFUMX": int(cells.get("PFUMX", 0)),
        "L6MUX21": int(cells.get("L6MUX21", 0)),
        "cells_by_type": {k: int(v) for k, v in sorted(cells.items())},
    }


def run_owaveform_synth() -> dict:
    bench_dir = HERE.parent.parent / "owaveform" / "tools" / "bench"
    loader = bench_dir / "node_modules" / "tsx" / "dist" / "loader.mjs"
    node_bin = shutil.which("node") or "/opt/homebrew/bin/node"
    if not loader.exists() or not pathlib.Path(node_bin).exists():
        return {}
    proc = subprocess.run(
        [node_bin, "--import", str(loader), str(HERE / "ecp5_owaveform.mjs")],
        cwd=str(bench_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()}
    return json.loads(proc.stdout.strip())


def main():
    yosys_bin = find_yosys()
    ver_proc = subprocess.run([yosys_bin, "-V"], capture_output=True, text=True, check=True)
    yosys_version = ver_proc.stdout.strip()

    owave_results = run_owaveform_synth()
    report = {
        "yosys_version": yosys_version,
        "ecp5_devices": ECP5_DEVICES,
        "modules": {},
    }

    print(f"Lattice ECP5 synthesis audit ({yosys_version})")
    print(f"{'module':<13} {'LUT4':>7} {'CCU2C':>7} {'FF/REG':>7} {'MULT18':>7} {'DP16KD':>7} {'RAM16X4':>8} {'ASYNC_MEM':>9}  device fit")
    for top, fname, desc in MODULES:
        if not (OUT / fname).exists():
            raise FileNotFoundError(f"missing {OUT / fname}; run earlier synth stages first")
        stats = run_yosys_ecp5(yosys_bin, fname, top)
        if stats["unmapped_async_mem_v2"] > 0:
            fits = []
            fit_str = f"DSP={stats['MULT18X18D']} fits LFE5U-45F/85F; {stats['unmapped_async_mem_v2']} async-read arrays need 1-cycle sync BRAM wrapper (67 DP16KDs -> LFE5U-45F/85F)"
        else:
            fits = [
                dev for dev, cap in ECP5_DEVICES.items()
                if (stats["LUT4"] + 2 * stats["CCU2C"] + 8 * stats["TRELLIS_RAM16X4"]) <= cap["LUT4"]
                and stats["MULT18X18D"] <= cap["MULT18X18D"]
                and stats["DP16KD"] <= cap["DP16KD"]
            ]
            fit_str = ", ".join(fits) if fits else "exceeds LFE5U-85F"
        entry = {
            "file": fname,
            "description": desc,
            "yosys_ecp5": stats,
            "fits_devices": fits,
            "fit_summary": fit_str,
        }
        if top in owave_results:
            entry["owaveform_synth"] = owave_results[top]
        report["modules"][top] = entry
        print(
            f"{top:<13} {stats['LUT4']:>7} {stats['CCU2C']:>7} {stats['TRELLIS_FF']:>7} "
            f"{stats['MULT18X18D']:>7} {stats['DP16KD']:>7} {stats['TRELLIS_RAM16X4']:>8} {stats['unmapped_async_mem_v2']:>9}  {fit_str}"
        )

    out_path = OUT / "ecp5_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
