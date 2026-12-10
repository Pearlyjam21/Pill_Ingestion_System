# Pill-Taking Detection Project

Computer-vision experiments for detecting pill-taking gestures from video. The current analyzer scores hand-to-mouth / mouth-activity events and exports detailed debug workbooks for review.

## Main files

- `analyze_videos.py` — batch analyzer for `EatTrue/` and `EatFalse/` videos; writes an Excel workbook.
- `old.py` — current event/frame scoring implementation used by `analyze_videos.py`.
- `event_style.py` — event-style classification helpers.
- `test_*.py` — characterization and regression tests for workbook headers, event style, scoring, and uncertainty bands.
- `requirements.txt` — Python dependencies for a fresh environment.

Older one-off scripts, historical Excel outputs, local videos, model weights, and training outputs remain in the local folder but are ignored by Git so the repository stays focused.

## Setup

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On Windows Git Bash, keep using POSIX shell syntax. The existing local environment is `.venv/Scripts/python.exe`.

## Run tests

```bash
./.venv/Scripts/python.exe -m unittest discover -v
```

## Run analyzer

```bash
./.venv/Scripts/python.exe analyze_videos.py --output feature2e.xlsx
```

The analyzer expects local videos in:

```text
EatTrue/*.mp4
EatFalse/*.mp4
```

Those videos are intentionally ignored by Git because they are large and may be private. Add a small sample dataset or release asset later if public reproducibility is needed.

## GitHub hygiene

Ignored by default:

- virtual environments
- caches
- generated Excel workbooks
- YOLO training outputs under `runs/`
- local videos under `EatTrue/` and `EatFalse/`
- model weights such as `*.pt`
- archived historical files under `_archive/`
