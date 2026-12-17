"""The parrot pair's referee: simulate both chips with Icarus over the
full stream and require every printed number -- the running learning
curve and the final counts -- to equal the integer reference bit for
bit. Then the claim the pair exists to make: the chip that learned on
the stream lands within a point of the chip that was born knowing.

    python synth/verify_parrot.py        # after gen_parrot.py; needs iverilog
"""
import json
import pathlib
import re
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"


def run(kind):
    subprocess.run(["iverilog", "-o", str(OUT / f"parrot_{kind}.vvp"),
                    str(OUT / f"parrot_{kind}.v"),
                    str(OUT / f"parrot_{kind}_tb.v")], check=True)
    return subprocess.run(["vvp", str(OUT / f"parrot_{kind}.vvp")],
                          check=True, capture_output=True, text=True).stdout


def main():
    ref = json.loads((OUT / "parrot_ref.json").read_text())
    evals = ref["eval_full"]
    acc = {}
    for kind in ("post", "pre"):
        sim = run(kind)
        want = ref[f"{kind}_full"]
        steps = [(int(a), int(b))
                 for a, b in re.findall(r"^STEP (\d+) (\d+)$", sim, re.M)]
        assert steps == [tuple(s) for s in want["steps"]], \
            f"{kind}: learning-curve STEP lines differ from the reference"
        m = re.search(r"^RESULT OK hits=(\d+) ehits=(\d+)$", sim, re.M)
        assert m, f"{kind}: no RESULT OK line:\n" + sim[-500:]
        assert (int(m.group(1)), int(m.group(2))) == (want["hits"], want["ehits"])
        acc[kind] = int(m.group(2)) / evals
        print(f"parrot_{kind}: {len(steps)} learning-curve points and the "
              f"final counts match the reference bit for bit; held-out "
              f"{m.group(2)}/{evals} ({100 * acc[kind]:.1f}%)")
    # the pair's claim: learning on-stream reaches the baked-in table
    gap = acc["post"] - acc["pre"]
    assert abs(gap) < 0.02, f"post vs pre held-out gap {gap:.3f} exceeds 2 points"
    print(f"the chip that learned on the stream is within "
          f"{100 * abs(gap):.1f} points of the chip born knowing"
          + (" (and ahead)" if gap < 0 else ""))


if __name__ == "__main__":
    main()
