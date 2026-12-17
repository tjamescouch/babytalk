"""Stage 1's referee: simulate the generated head with Icarus Verilog
and require the RTL's integer logits and argmax to equal the reference
forward bit for bit.

    python synth/verify.py          # after gen.py; needs iverilog
"""
import json
import pathlib
import re
import subprocess

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"


def main():
    ref = json.loads((OUT / "talk_ref.json").read_text())
    W = np.load(OUT / "talk_weights.npz")
    frac = ref["frac"]
    wq = np.rint(np.asarray(W["Wo"]) * (1 << frac)).astype(np.int64)

    subprocess.run(["iverilog", "-o", str(OUT / "head.vvp"),
                    str(OUT / "talk_head.v"), str(OUT / "talk_head_tb.v")], check=True)
    sim = subprocess.run(["vvp", str(OUT / "head.vvp")], check=True,
                         capture_output=True, text=True).stdout

    checked = 0
    for line in sim.splitlines():
        m = re.match(r"SAMPLE (\d+): pred=(\d+) (.*) done=1", line)
        if not m:
            continue
        i, pred = int(m.group(1)), int(m.group(2))
        ys = [int(v) for _, v in sorted(
            ((int(k), v) for k, v in re.findall(r"y(\d+)=(-?\d+)", m.group(3))))]
        xq = np.asarray(ref["head_in"][i], dtype=np.int64)
        want = (wq @ xq) >> frac                     # the reference MAC, Q5.11
        assert ys == want.tolist(), f"sample {i}: RTL logits differ"
        assert pred == int(want.argmax()) == ref["argmax"][i], f"sample {i}: argmax"
        checked += 1
    assert checked == 8, f"saw {checked} samples, expected 8"
    print(f"RTL == reference on all {checked} probes, bit for bit; "
          f"hardware argmax == the float model's next character on each")


if __name__ == "__main__":
    main()
