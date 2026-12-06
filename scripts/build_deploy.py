"""Assemble deploy/: a self-contained Vercel project (one FastAPI function + the static front end).

    python scripts/build_deploy.py [--input-pipeline ../mlproj-ieee]

What goes in, and what is refused:
  * the active pipeline's selected model, its sealed test rows, answer key and validation pool. The pool is shown
    row by row on the site, so it must be FraudLens-Synth: the IEEE-CIS terms forbid republishing real rows, and
    the script stops if the active pipeline is anything else;
  * reports/ (the active result set) and reports/<name>/ (archived result sets), copying only aggregate files;
  * the built front end (web/dist) as public/, served from Vercel's CDN;
  * optionally, a second model that scores typed-in transactions (the Input lab), taken from another pipeline
    checkout: its weights, preprocessor, calibrator, threshold and the aggregate input template, never its rows.
The answer key sits inside the function bundle only; public/ holds nothing but the front end.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy"
TORCH = "https://download.pytorch.org/whl/cpu/torch-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
PINS = ["numpy==2.2.6", "pandas==2.3.3", "pyarrow==25.0.1", "scikit-learn==1.7.2", "scipy==1.15.3",
        "fastapi==0.162.5", "python-multipart==0.0.32"]
RUN_FILES = ["config.json", "model.pt", "preprocessor.pkl", "calibrator.pkl", "threshold.json", "model_card.json"]
ARCHIVE_FILES = ["results.json", "results.md", "preregistration.md", "experiments.json", "runs.csv",
                 "web/training.json", "web/importance.json"]

APP_PY = '''"""Vercel entrypoint: the FraudLens FastAPI app, read-only, with live retraining off."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
os.environ.setdefault("FRAUDLENS_ROOT", str(HERE))
os.environ.setdefault("FRAUDLENS_LIVE_TRAINING", "0")
if (HERE / "artifacts" / "input_model" / "model.pt").exists():
    os.environ.setdefault("FRAUDLENS_INPUT_RUN_DIR", str(HERE / "artifacts" / "input_model"))
if not os.environ.get("FRAUDLENS_SECRET"):
    print("FRAUDLENS_SECRET is not set: challenge tokens will not survive a new instance", file=sys.stderr)

from fraudlens.server.app import app  # noqa: E402,F401
'''

VERCEL_JSON = {
    "$schema": "https://openapi.vercel.sh/vercel.json",
    "framework": "fastapi",
    "functions": {"app.py": {"maxDuration": 120, "excludeFiles": "{**/__pycache__/**,**/*.pyc}"}},
    "headers": [{"source": "/assets/(.*)", "headers": [{"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}]}],
}


def copy(src: Path, dst: Path) -> None:
    if not src.exists():
        sys.exit(f"missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_*tmp*"))
    else:
        shutil.copy2(src, dst)


def run_dir_files(pipeline: Path, run_id: str, dst: Path) -> dict:
    rd = pipeline / "artifacts" / "models" / run_id
    cfg = json.loads((rd / "config.json").read_text())
    for f in RUN_FILES:
        src = rd / f
        if f == "preprocessor.pkl" and not src.exists():
            src = pipeline / "data" / "processed" / "arrays" / cfg["feature_set"] / "preprocessor.pkl"
        copy(src, dst / f)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-pipeline", type=Path, help="checkout whose selected model scores typed-in transactions")
    ap.add_argument("--skip-web-build", action="store_true")
    a = ap.parse_args()

    manifest = json.loads((ROOT / "artifacts" / "splits" / "manifest.json").read_text())
    if manifest.get("source") != "synth":
        sys.exit(f"the active pipeline is {manifest.get('source')!r}: its rows would be published. Deploy from a synth checkout.")
    OUT.mkdir(exist_ok=True)
    for child in OUT.iterdir():                      # keep .vercel/ (the project link) across rebuilds
        if child.name != ".vercel":
            shutil.rmtree(child) if child.is_dir() else child.unlink()

    if not a.skip_web_build:
        subprocess.run(["npm", "run", "build"], cwd=ROOT / "web", check=True)
    copy(ROOT / "web" / "dist", OUT / "public")
    copy(ROOT / "src" / "fraudlens", OUT / "src" / "fraudlens")

    sel = json.loads((ROOT / "artifacts" / "selected.json").read_text())
    copy(ROOT / "artifacts" / "selected.json", OUT / "artifacts" / "selected.json")
    run_dir_files(ROOT, sel["run_id"], OUT / "artifacts" / "models" / sel["run_id"])
    for f in ("manifest.json", "input_template.json"):
        copy(ROOT / "artifacts" / "splits" / f, OUT / "artifacts" / "splits" / f)
    for f in ("test_X.parquet", "answer_key.parquet"):
        copy(ROOT / "artifacts" / "sealed" / f, OUT / "artifacts" / "sealed" / f)
    copy(ROOT / "data" / "processed" / "val.parquet", OUT / "data" / "processed" / "val.parquet")

    for f in ("results.json", "results.md", "preregistration.md", "experiments.json", "runs.csv"):
        copy(ROOT / "reports" / f, OUT / "reports" / f)
    copy(ROOT / "reports" / "web", OUT / "reports" / "web")
    for d in sorted(p for p in (ROOT / "reports").iterdir() if p.is_dir() and (p / "results.json").exists()):
        for f in ARCHIVE_FILES:
            if (d / f).exists():
                copy(d / f, OUT / "reports" / d.name / f)

    if a.input_pipeline:
        p = a.input_pipeline.resolve()
        isel = json.loads((p / "artifacts" / "selected.json").read_text())
        dst = OUT / "artifacts" / "input_model"
        run_dir_files(p, isel["run_id"], dst)
        tpl = p / "artifacts" / "splits" / "input_template.json"
        t = json.loads(tpl.read_text())
        if set(t) - {"source", "t0", "products", "note"}:
            sys.exit(f"unexpected keys in {tpl}: refusing to ship it")
        copy(tpl, dst / "input_template.json")
        print(f"input model: {isel['run_id']} from {t['source']}")

    (OUT / "app.py").write_text(APP_PY)
    (OUT / ".python-version").write_text("3.12\n")
    (OUT / "pyproject.toml").write_text(
        '[project]\nname = "fraudlens-web"\nversion = "0.4.0"\nrequires-python = "==3.12.*"\ndependencies = [\n'
        + "".join(f'  "{d}",\n' for d in [f"torch @ {TORCH}"] + PINS)
        + ']\n\n[tool.vercel]\nentrypoint = "app:app"\n')
    (OUT / "vercel.json").write_text(json.dumps(VERCEL_JSON, indent=2) + "\n")
    (OUT / ".vercelignore").write_text(".venv\n__pycache__\n*.pyc\n.env*\n.gitignore\n")

    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"deploy/ ready: {size / 2**20:.0f} MB of files before dependencies")


if __name__ == "__main__":
    main()
