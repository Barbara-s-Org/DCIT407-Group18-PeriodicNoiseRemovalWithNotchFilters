#!/usr/bin/env bash
# Creates the Group 18 project structure, commits it and pushes it to main.
# Run from anywhere inside the repo:  bash make_structure.sh
set -e
cd "$(git rev-parse --show-toplevel)"
git pull --rebase origin main

# Folders that start empty get a .gitkeep so Git keeps them
for d in data/clean data/noisy data/real notebooks tests results report/figures slides demo docs; do
  mkdir -p "$d"
  [ -e "$d/.gitkeep" ] || touch "$d/.gitkeep"
done
mkdir -p src
[ -f src/__init__.py ] || : > src/__init__.py

mk() { [ -f "$1" ] || printf '%s\n' "$2" > "$1"; }

mk src/noise.py   '"""Noise generation: stripes, moire and multi-frequency patterns. Owner: Role 3 (issue [S1] R3)."""'
mk src/fourier.py '"""FFT utilities: fft2, centred spectrum, inverse FFT, plots. Owner: Role 4 (issue [S1] R4)."""'
mk src/detect.py  '"""Automatic peak detection in the spectrum. Owner: Role 7 (issue [S1] R7)."""'
mk src/metrics.py '"""PSNR, SSIM and timing. Owner: Role 8 (issue [S1] R8)."""'
mk src/filters.py '"""Notch filters. Role 5 owns the ideal notch section, Role 6 owns the Butterworth and Gaussian section.
Keep your code inside your own section so your pull requests do not clash."""


# ===== IDEAL NOTCH (Role 5, issue [S1] R5) =====



# ===== BUTTERWORTH AND GAUSSIAN NOTCH (Role 6, issue [S1] R6) =====
'

mk requirements.txt 'numpy
scipy
scikit-image
opencv-python-headless
matplotlib
pandas
jupyter
streamlit
pytest'

mk .gitignore '__pycache__/
*.pyc
.ipynb_checkpoints/
.venv/
.DS_Store
.pytest_cache/'

# Update the structure shown in README.md (adds docs/, demo/, tests/, data/real/)
python3 - << 'PY'
import re, pathlib
p = pathlib.Path("README.md")
if p.exists():
    s = p.read_text(encoding="utf-8")
    new = """```
.
├── README.md
├── requirements.txt
├── data/
│   ├── clean/          # original images
│   ├── noisy/          # images with synthetic periodic noise
│   └── real/           # real scanned or printed images
├── notebooks/
│   └── pipeline.ipynb  # main pipeline notebook
├── src/
│   ├── noise.py        # noise generation
│   ├── fourier.py      # FFT utilities
│   ├── filters.py      # notch filters
│   ├── detect.py       # automatic peak detection
│   └── metrics.py      # PSNR, SSIM, timing
├── tests/              # small tests for each module
├── docs/               # interfaces.md, notes, parameters
├── demo/               # demo app
├── results/            # tables and figures
├── report/
│   └── figures/
└── slides/
```"""
    s2 = re.sub(r"```\n\.\n├── README\.md.*?```", lambda m: new, s, count=1, flags=re.S)
    p.write_text(s2, encoding="utf-8")
PY

git add -A
git commit -m "Add project structure, starter files and requirements"
git push origin main
echo
echo "Done. The structure is now on main. Everyone can run: git pull"
