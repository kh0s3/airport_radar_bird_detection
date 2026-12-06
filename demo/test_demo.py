"""Automated end-to-end test of the classroom demo (no browser needed).

1. Streamlit AppTest runs demo/app_demo.py headlessly, from the repo root AND from demo/,
   through every curated scenario, the velocity slider and the live dual-bird merger, checks
   there is no exception, that each sample's decision is as expected, and that the app offers
   exactly two modes (no upload).
2. A real Streamlit server is started from both working directories with
   "python -m streamlit run ..." and its /_stcore/health endpoint must answer "ok".

Usage (from the project root):  .venv\\Scripts\\python demo\\test_demo.py
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
sys.path.insert(0, str(DEMO))

import numpy as np  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import demo_core as dc  # noqa: E402

EXPECTED = {"01_seagull.npz": "BIRD", "02_pigeon.npz": "BIRD", "03_black_headed_gull.npz": "BIRD",
            "04_flock.npz": "BIRD", "05_drone_hover.npz": "DRONE", "06_drone_2.npz": "DRONE",
            "07_clutter_reflector.npz": "CLUTTER", "08_trash.npz": "CLUTTER", "09_human_run.npz": "UNKNOWN",
            "10_human_walk_missed.npz": "BIRD"}
failures = []


def check(cond, msg):
    print(f"  {'OK ' if cond else 'BAD'} {msg}")
    if not cond:
        failures.append(msg)


def banner(at) -> str:
    return next((m.value for m in at.markdown if "Action:" in m.value), "")


def run_apptest(cwd: Path, script: str) -> None:
    os.chdir(cwd)
    print(f"\n[AppTest] cwd = {cwd.name or cwd}, script = {script}")
    t = time.time()
    at = AppTest.from_file(str((cwd / script).resolve()), default_timeout=180).run()   # cwd stays as set
    check(not at.exception, f"first render without exception ({time.time() - t:.1f} s, models loaded)")
    titles = {s["title"]: s["file"] for s in dc.list_samples()}
    for title, f in titles.items():
        at.sidebar.selectbox[0].select(title).run()
        b = banner(at)
        check(not at.exception and EXPECTED[f] in b, f"{f:<28} -> {b.split('</div>')[0].split('>')[-1]}")
    # velocity slider on the hovering drone
    at.sidebar.selectbox[0].select("Commercial drone (hovering)").run()
    for v in (-8.0, -4.0, 4.0, 8.0):
        at.sidebar.slider[0].set_value(v).run()
        check(not at.exception and "DRONE" in banner(at), f"hovering drone shifted {v:+.0f} m/s still DRONE")
    at.sidebar.slider[0].set_value(0.0).run()
    # live dual-bird merger
    at.sidebar.radio[0].set_value("Live dual-bird merger").run()
    check(not at.exception and "BIRD" in banner(at), "live dual-bird merger (default: seagull + gull, +3 m/s) -> BIRD")
    for name, v in (("Bird 2 Doppler offset (m/s)", -3.0), ("Bird 2 time offset (ms)", 2.0),
                    ("Alpha blending  I = a I1 + (1 - a) I2", 0.35)):
        s = next(x for x in at.sidebar.slider if x.label == name)
        s.set_value(v).run()
        check(not at.exception, f"merger slider '{name}' = {v}")
    b = banner(at)
    check("BIRD" in b or ("UNKNOWN" in b and "classifier alone: bird" in b and any("unknown-object gate fires"
          in w.value for w in at.warning)), "merged pair -> BIRD, or UNKNOWN with the classifier still saying bird + note")
    # locked-down interface: exactly two modes, no file uploader anywhere
    check(list(at.sidebar.radio[0].options) == ["Curated airport scenarios", "Live dual-bird merger"],
          "exactly two modes offered (no upload)")
    check(len(at.get("file_uploader")) == 0, "no file uploader on the page")


def test_server(cwd: Path, script: str, port: int) -> None:
    print(f"\n[server] python -m streamlit run {script}  (cwd {cwd.name}), port {port}")
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", script, "--server.port", str(port)], cwd=cwd,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ok, listen = False, set()
    try:
        for _ in range(60):
            time.sleep(1)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
                    ok = r.read().decode().strip() == "ok"
                if ok:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                        ok = r.status == 200
                    import psutil                           # which addresses does the server listen on?
                    procs = [psutil.Process(proc.pid)] + psutil.Process(proc.pid).children(recursive=True)
                    listen = {c.laddr.ip for pr in procs for c in pr.net_connections(kind="inet")
                              if c.status == psutil.CONN_LISTEN and c.laddr.port == port}
                    break
            except OSError:
                if proc.poll() is not None:
                    break
    finally:
        proc.terminate()
        out = proc.communicate(timeout=20)[0].decode(errors="replace")
    check(ok, f"server healthy at http://127.0.0.1:{port}")
    check(listen == {"127.0.0.1"}, f"server listens on loopback only: {sorted(listen)}")
    check("Network URL" not in out and "External URL" not in out, "no network / external URL printed")
    if not ok:
        print(out[-2000:])


if __name__ == "__main__":
    run_apptest(ROOT, "demo/app_demo.py")
    run_apptest(DEMO, "app_demo.py")
    os.chdir(ROOT)
    test_server(ROOT, "demo/app_demo.py", 8599)
    test_server(DEMO, "app_demo.py", 8598)
    print(f"\n{'DEMO VERIFIED: no errors from the repo root or from demo/.' if not failures else 'FAILURES: ' + str(failures)}")
    sys.exit(1 if failures else 0)
