"""Build (and optionally push) the private Kaggle notebook that runs Test B on the full P2I-LReg dataset.

The notebook is one self-contained script: it unpacks our code (bench/, adapter/) embedded below, clones
PIVOTS from GitHub (the released weights are in the repository), installs the few missing packages, finds the
P2I-LReg patient folders under /kaggle/input and runs `python -m bench.test_b` on all of them with a GPU.
Results land in the notebook's output (results.json, results.md, run.log).

    python -m bench.kaggle_test_b --user <kaggle user> [--push]
    kaggle kernels status <user>/p2i-lreg-test-b
    kaggle kernels output <user>/p2i-lreg-test-b -p out/bench/test_b_kaggle

Only P2I-LReg (public on Kaggle) is used here. Nothing from LLR-LUS goes into the notebook.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SLUG = "p2i-lreg-test-b"
DATASET = "junezhou001/p2i-lreg"
PIVOTS_GIT = "https://github.com/pengliu-nct/PIVOTS.git"
PIVOTS_COMMIT = "045b736"          # the version the local runs used

RUNNER = r'''
import base64, io, os, subprocess, sys, tarfile, glob
work = "/kaggle/working"
code = os.path.join(work, "code")
os.makedirs(code, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_B64))).extractall(code)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open3d==0.20.0", "vtk==9.7.2", "pymeshfix", "easydict", "tqdm",
                "pyyaml", "opencv-python-headless", "scipy"], check=True)
pivots = os.path.join(work, "PIVOTS")
if not os.path.exists(pivots):
    subprocess.run(["git", "clone", "-q", PIVOTS_GIT, pivots], check=True)
    subprocess.run(["git", "-C", pivots, "checkout", "-q", PIVOTS_COMMIT], check=True)
models = glob.glob("/kaggle/input/**/01/model/reconstructed_mesh_world_m.obj", recursive=True)
assert models, "P2I-LReg not found under /kaggle/input"
root = os.path.dirname(os.path.dirname(os.path.dirname(models[0])))
import open3d, vtk as _vtk; print("open3d", open3d.__version__, "vtk", _vtk.vtkVersion.GetVTKVersion(), flush=True)
print("P2I-LReg root:", root, "patients:", sorted(d for d in os.listdir(root) if d.isdigit()), flush=True)
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
env = dict(os.environ, PIVOTS_REPO=pivots, PYTHONPATH=code)
with open(os.path.join(work, "run.log"), "w") as log:
    resume = os.path.join(code, "resume.json")
    extra = ["--resume", resume] if os.path.exists(resume) else []
    p = subprocess.Popen([sys.executable, "-m", "bench.test_b", "--root", root, "--device", device,
                          "--out", work] + extra, cwd=code, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        log.write(line); log.flush()
        if not line.startswith(("Loading", "Saving", "Looking", "point_cloud", "\t", "  ")):
            print(line, end="", flush=True)
    sys.exit(p.wait())
'''


def code_archive(resume: Path | None = None) -> str:
    """bench/ and adapter/ sources, plus (optionally) an earlier run's results.json (scores only) to resume from."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        if resume:
            tar.add(resume, arcname="resume.json")
        for pkg in ("bench", "adapter"):
            for f in sorted((REPO / pkg).rglob("*.py")):
                tar.add(f, arcname=str(f.relative_to(REPO)))
    return base64.b64encode(buf.getvalue()).decode()


def build(user: str, out: Path, resume: Path | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    script = (f"CODE_B64 = {code_archive(resume)!r}\nPIVOTS_GIT = {PIVOTS_GIT!r}\nPIVOTS_COMMIT = {PIVOTS_COMMIT!r}\n"
              + RUNNER)
    (out / "test_b.py").write_text(script)
    meta = {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": "test_b.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--out", type=Path, default=REPO / "out/bench/kaggle_test_b")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--resume", type=Path, help="results.json of an earlier (same-code) run to continue")
    a = ap.parse_args()
    folder = build(a.user, a.out, a.resume)
    print(f"Built {folder}")
    if a.push:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], check=True)


if __name__ == "__main__":
    main()
