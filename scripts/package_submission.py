"""Build the Microsoft Teams submission folder required by the project specification:
"a well-organized Jupyter notebook" + "any additional resources or datasets used in a separate folder".

    submission/
    ├── MIAI504_Presentation.pptx          (built by scripts/build_presentation.py)
    ├── submission_package_light.zip       notebook + resources/ (code, figures, demo, checkpoints)
    └── submission_package_full.zip        same + resources/data/processed/spectrograms.npz (self-contained)

Inside each zip:
    MIAI504_Radar_Project.ipynb            executed, all outputs embedded (top level)
    PACKAGE_README.md
    resources/  src/ scripts/ demo/ outputs/ .streamlit/ README.md TASK.md requirements.txt
                saved_models/ (resnet50_finetuned, baseline_cnn, tuned_cnn, anomaly_knn, phase3/S3)
                data/processed/build_report.json (+ spectrograms.npz in the full package)

Usage (from the project root):
    .venv\\Scripts\\python scripts\\package_submission.py              # both zips (default)
    .venv\\Scripts\\python scripts\\package_submission.py --light-only
    .venv\\Scripts\\python scripts\\package_submission.py --full-only
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
NOTEBOOK = ROOT / "MIAI504_Radar_Project.ipynb"
DECK = SUBMISSION / "MIAI504_Presentation.pptx"
CHECKPOINTS = ["resnet50_finetuned.pth", "baseline_cnn.pth", "tuned_cnn.pth", "anomaly_knn.pt", "phase3/S3.pth"]
FOLDERS = ["src", "scripts", "demo", "outputs", ".streamlit"]
FILES = ["README.md", "TASK.md", "requirements.txt"]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")
OLD_CLUTTER = [ROOT / "submission_package", ROOT / "submission_package.zip"]

PACKAGE_README = """# MIAI 504 Project: Airport Perimeter Radar Micro-Doppler Classification ({kind} package)

**Deliverable:** `MIAI504_Radar_Project.ipynb`, fully executed: every table, figure and test result is embedded and can be read without running anything.

**Resources** (`resources/`): the code (`src/`, `scripts/`), the offline classroom demo (`demo/`), all generated figures and metrics (`outputs/`), the trained checkpoints (`saved_models/`), and the technical report (`README.md`) and task log (`TASK.md`).

Dataset: *Radar measurements on drones, birds and humans with a 77 GHz FMCW sensor*, Zenodo record 5845259 (CC-BY-4.0). {data_note}

## Re-running (Windows, Python 3.12, NVIDIA GPU optional)

```bash
cd resources
py -3.12 -m venv .venv
.venv\\Scripts\\python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
.venv\\Scripts\\python -m pip install -r requirements.txt
cd ..
resources\\.venv\\Scripts\\python -m nbconvert --to notebook --execute --inplace MIAI504_Radar_Project.ipynb
```

The notebook finds `resources/` automatically. Live demo (offline, local only): `resources\\.venv\\Scripts\\python -m streamlit run resources\\demo\\app_demo.py`, then open http://127.0.0.1:8501 (see `resources/demo/README_DEMO.md`).
"""


def stage(dest: Path, include_data: bool) -> None:
    """Copy the package layout into dest (a fresh folder)."""
    res = dest / "resources"
    res.mkdir(parents=True)
    shutil.copy2(NOTEBOOK, dest / NOTEBOOK.name)
    for d in FOLDERS:
        shutil.copytree(ROOT / d, res / d, ignore=IGNORE)
    for f in FILES:
        shutil.copy2(ROOT / f, res / f)
    for c in CHECKPOINTS:
        src = ROOT / "saved_models" / c
        if not src.exists():
            sys.exit(f"missing checkpoint saved_models/{c}: train the models first")
        (res / "saved_models" / c).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, res / "saved_models" / c)
    (res / "data" / "processed").mkdir(parents=True)
    shutil.copy2(ROOT / "data" / "processed" / "build_report.json", res / "data" / "processed" / "build_report.json")
    if include_data:
        shutil.copy2(ROOT / "data" / "processed" / "spectrograms.npz", res / "data" / "processed" / "spectrograms.npz")
        note = ("The processed dataset (`resources/data/processed/spectrograms.npz`, 8,063 spectrograms) is included, "
                "so the notebook re-executes without any download.")
    else:
        note = ("The processed dataset (177 MB) is not included in this light package; use the full package, or rebuild "
                "it from `resources/` with `python scripts/download_data.py` (143 MB download) and "
                "`python scripts/explore_and_preprocess.py`.")
    (dest / "PACKAGE_README.md").write_text(PACKAGE_README.format(kind="full" if include_data else "light",
                                                                  data_note=note), encoding="utf-8")


def make_zip(src_dir: Path, zip_path: Path) -> None:
    """Zip the CONTENTS of src_dir (notebook at the zip root)."""
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(src_dir.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(src_dir).as_posix())


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--light-only", action="store_true")
    g.add_argument("--full-only", action="store_true")
    args = ap.parse_args()

    for old in OLD_CLUTTER:                       # earlier layout: package folder / zip in the project root
        if old.is_dir():
            shutil.rmtree(old)
        elif old.exists():
            old.unlink()
    SUBMISSION.mkdir(exist_ok=True)
    builds = [("light", False), ("full", True)]
    if args.light_only:
        builds = builds[:1]
    if args.full_only:
        builds = builds[1:]
    for kind, data in builds:
        with tempfile.TemporaryDirectory() as tmp:
            stage(Path(tmp), data)
            z = SUBMISSION / f"submission_package_{kind}.zip"
            make_zip(Path(tmp), z)
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            raw = sum(i.file_size for i in zf.infolist())
        print(f"{z.name:<34} {z.stat().st_size / 1e6:7.1f} MB  ({len(names)} files, {raw / 1e6:.1f} MB unzipped)")
    if DECK.exists():
        print(f"{DECK.name:<34} {DECK.stat().st_size / 1e6:7.1f} MB")
    else:
        print("note: run scripts/build_presentation.py to add MIAI504_Presentation.pptx")
    print(f"Teams upload folder: {SUBMISSION}")


if __name__ == "__main__":
    main()
