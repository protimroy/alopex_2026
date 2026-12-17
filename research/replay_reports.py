"""Recreate selected report tables without modifying retained evidence."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
NMA = ROOT / "neural_manifold/nma_v1"


def run(folder, *args):
    subprocess.run([sys.executable, *args], cwd=folder, env=ENV, check=True)


def check(file, expected):
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"{file}: {digest} differs from {expected}. Check environment and numerical deltas.")
    print("SHA256 OK", file.name, digest, flush=True)


def replay(work):
    check(NMA/"nma/learner.py", "a8abb493f217902da3dc6ee8e7607719e7a20db4ef92db72288e0e86e07c8ef1")
    run(NMA, "-B", "-m", "unittest", "discover", "-s", "tests", "-v")
    for subdir, script, result, digest in [
        ("general_correlative_learning/GCL05", "verify.py", "results.csv",
         "f57f687c475f0558a75a339095c70f5990c69ad1a7fbe5f1b0f1d6810abaf2e1"),
        ("general_correlative_learning/GCL06", "run.py", "seed_results.csv",
         "c8d493c439edf587dc5588ab97c839dd13bf0fa8ad3af70e1328a08cfcd3b6df"),
        ("associative_neural_dynamics/AND04", "run.py", "summary.csv",
         "d55191c073060b832449db949f3b319ea7a2b56feea937af0a74f4b7a2e49161"),
    ]:
        folder = shutil.copytree(ROOT/subdir, work/subdir)
        run(folder, script)
        check(folder/result, digest)
    v = shutil.copytree(ROOT/"consequence_driven_variation/replay", work/"vra")
    run(v, "reconstruct.py")
    run(v, "vra13.py")
    check(v/"seed_summary.csv", "0b73fd1590290b08cd3ec135d7eb41705ab8748c70dd51dd14f044047763c591")
    (v/"seed_summary.csv").rename(v/"seed13.csv")
    run(v, "vra16.py", "input_states.npz")
    check(v/"seed_summary.csv", "f74cabbf54328bf3e0f12e98158262ddfaba9dba10baadadcdfedf9f027e8c8a")
    for name in ("seed_summary.csv", "bootstrap.csv", "checks.txt"):
        (v/name).rename(v/("vra16_"+name))
    run(v, "vra17.py")
    check(v/"runs.csv", "90342dea2b3bc12b2e0ba78aad7850539c48e154c38d3636dc531f9b45824ac4")
    run(ROOT/"feature_rotation", "run.py", "--out", str(work/"rotation"))
    for path in (ROOT/"feature_rotation/paired.csv", work/"rotation/paired.csv"):
        check(path, "394ae2fa2d8cfee2e55d54991a370a1bace899af0299a813364e12fead57dadf")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with tempfile.TemporaryDirectory() as tmp:
            replay(Path(tmp))
    elif len(sys.argv) == 2:
        directory = Path(sys.argv[1]).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        replay(directory)
    else:
        sys.exit("Usage: python replay_reports.py [NEW_OUTPUT_DIRECTORY]")
