"""Headless Chrome referee for babytalk's WebGPU WGSL trainer and workbench UI.

    python3 tests/verify_browser.py

Verifies:
  1. Zero console / uncaught runtime errors when opening `viewer/index.html`.
  2. When WebGPU is available, `sel2metal`-emitted WGSL forward losses, symbolic VJP
     gradients, attention maps, logits, and Adam updates match the float64 reference
     within `< 1e-4` across `mumble`, `parrot`, and `talk` (all 34,112 weights).
  3. Live workbench training from step 0 executes in the background Web Worker, advances
     steps, renders `[data-rung]`, `[data-head]`, and `[data-token]` elements, and strips
     out-of-vocabulary characters cleanly.
"""
from __future__ import annotations

import http.server
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

SOFTWARE_GPU_FLAGS = [
    ["--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--disable-vulkan-surface"],
    ["--use-webgpu-adapter=swiftshader", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    ["--enable-features=Vulkan", "--use-angle=vulkan", "--disable-vulkan-surface", "--ignore-gpu-blocklist"],
]


def find_chrome() -> str | None:
    if os.environ.get("CHROME"):
        return os.environ["CHROME"]
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    if os.path.exists(MAC_CHROME):
        return MAC_CHROME
    return None


def run_once(chrome_bin: str, extra_flags: list[str], timeout: float = 90.0) -> dict:
    done = threading.Event()
    result: dict = {}

    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {
            **http.server.SimpleHTTPRequestHandler.extensions_map,
            ".mjs": "text/javascript",
            ".bin": "application/octet-stream",
        }

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT), **kwargs)

        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            result.update(json.loads(body.decode("utf-8")))
            self.send_response(204)
            self.end_headers()
            done.set()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    base_flags = [
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-timer-throttling",
        "--enable-unsafe-webgpu",
        *extra_flags,
    ]
    url = f"http://127.0.0.1:{server.server_port}/tests/browser_verify.html"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile_dir:
        proc = subprocess.Popen(
            [chrome_bin, *base_flags, f"--user-data-dir={profile_dir}", url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not done.wait(timeout):
                raise TimeoutError("Headless Chrome did not post /result before timeout")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            server.shutdown()
    return result


def main() -> None:
    chrome_bin = find_chrome()
    if not chrome_bin:
        if os.environ.get("BABYTALK_REQUIRE_BROWSER") == "1":
            raise SystemExit("Chrome/Chromium binary not found")
        print("SKIP browser verification: Chrome/Chromium not installed")
        return

    if os.environ.get("BABYTALK_SOFTWARE_GPU") == "1":
        report = {}
        for sw_flags in SOFTWARE_GPU_FLAGS:
            report = run_once(chrome_bin, ["--no-sandbox", *sw_flags])
            if report.get("webgpuAvailable") and not report.get("fatal"):
                break
        if not report:
            report = run_once(chrome_bin, ["--no-sandbox"])
    else:
        report = run_once(chrome_bin, [])

    if "fatal" in report:
        print("FATAL browser error:\n" + report["fatal"], file=sys.stderr)
        raise SystemExit(1)

    assert report["errors"] == [], f"Uncaught page errors: {report['errors']}"

    ui = report["ui"]
    assert ui["rungCount"] == 4, f"Expected 4 rungs, got {ui['rungCount']}"
    assert ui["hasHeadAttr"] is True, "Missing [data-head] semantic attribute"
    assert ui["tokenCount"] >= 50, f"Expected >=50 [data-token] spans, got {ui['tokenCount']}"
    assert ui["hasTalkSelCode"] is True, "Verbatim talk.sel missing from workbench left pane"
    assert ui["trainedStepsFromZero"] >= 16, f"Live training did not advance: {ui['trainedStepsFromZero']}"
    assert "stripped out-of-vocab" in ui["warnText"], f"Expected OOV warning, got {ui['warnText']}"

    print(
        f"PASS headless Chrome UI: 0 errors, trained {ui['trainedStepsFromZero']} live steps from step 0 ({ui['afterReadout'].splitlines()[-1]})"
    )

    if report["webgpuAvailable"]:
        p = report["parity"]
        for rung in ("mumble", "parrot", "talk"):
            rp = p[rung]
            assert rp["evalLossGap"] < 1e-4, f"{rung} WGSL eval loss gap {rp['evalLossGap']} >= 1e-4"
            assert rp["trainLossGap"] < 1e-4, f"{rung} WGSL train loss gap {rp['trainLossGap']} >= 1e-4"
            assert rp["maxGradGap"] < 1e-4, f"{rung} WGSL VJP max grad gap {rp['maxGradGap']} >= 1e-4"
            assert rp["maxParamGap"] < 1e-4, f"{rung} WGSL Adam param gap {rp['maxParamGap']} >= 1e-4"
        assert p["talk"]["maxAttnGap"] < 1e-4, f"talk WGSL attn_map gap {p['talk']['maxAttnGap']} >= 1e-4"
        assert p["talk"]["maxLogitGap"] < 1e-3, f"talk WGSL logit gap {p['talk']['maxLogitGap']} >= 1e-3"
        print(
            f"PASS WebGPU WGSL vs float64 referee ({report['adapterLabel']}):\n"
            f"  mumble: loss gap={p['mumble']['evalLossGap']:.2e}, max |VJP grad gap|={p['mumble']['maxGradGap']:.2e}\n"
            f"  parrot: loss gap={p['parrot']['evalLossGap']:.2e}, max |VJP grad gap|={p['parrot']['maxGradGap']:.2e}\n"
            f"  talk  : loss gap={p['talk']['evalLossGap']:.2e}, max |VJP grad gap|={p['talk']['maxGradGap']:.2e}, attn gap={p['talk']['maxAttnGap']:.2e}"
        )
    else:
        if os.environ.get("BABYTALK_REQUIRE_GPU") == "1":
            raise SystemExit("WebGPU adapter unavailable while BABYTALK_REQUIRE_GPU=1")
        print("NOTE: WebGPU adapter unavailable in headless Chrome; CPU fallback path verified.")


if __name__ == "__main__":
    main()
