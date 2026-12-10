# Pill Ingestion System

Computer-vision tools for studying pill-taking gestures from video: a batch analyzer, a live camera viewer, and an evaluation harness for the MedAiCarePlus intake pipeline. The project examines hand-to-mouth motion, mouth activity, hand ownership, depth, and nearby objects, with recorded results for lighting and preprocessing experiments.

## What is included

| Workflow | Entry point | Output |
|---|---|---|
| Analyze labeled videos | [`analyze_videos.py`](analyze_videos.py) | Excel workbook with event scores and frame-level diagnostics |
| View a webcam, video, or Reachy Mini stream | [`harness/live_camera.py`](harness/live_camera.py) | Six-panel view of landmarks, hand ownership, depth, objects, intake state, and decisions |
| Evaluate the MedAiCarePlus pipeline | [`harness/run_intake_eval.py`](harness/run_intake_eval.py) | Per-clip JSON traces and a run summary |
| Compare experiments | [`harness/confusion.py`](harness/confusion.py), [`harness/preprocess_compare.py`](harness/preprocess_compare.py) | Confusion matrices and comparisons across lighting, source, and preprocessing |

The batch analyzer uses [`old.py`](old.py) and [`event_style.py`](event_style.py). The live viewer and evaluation harness use a **separate MedAiCarePlus checkout and its runtime**; that application's `app/` source and Docker image are not included here. Results below describe the MedAiCarePlus experiments, not the standalone batch analyzer.

## Batch analyzer setup

From the repository root, in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place your local MP4 files in these folders:

```text
EatTrue/     # Videos where the pill was taken
EatFalse/    # Videos where the pill was not taken
```

Run the analyzer and its regression tests:

```powershell
.\.venv\Scripts\python.exe analyze_videos.py --output analysis.xlsx
.\.venv\Scripts\python.exe -m unittest discover -v
```

Use `--true-dir` and `--false-dir` to select other input folders. `--help` lists scoring and debug options. Direct YOLO pill detection is disabled in the default batch runtime; its scores come from gesture and mouth features.

On macOS or Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

## Live camera viewer

The viewer needs Docker, a compatible MedAiCarePlus checkout with its landmark models, and the `medcareai2-app` image built from that project. Installing this repository's `requirements.txt` alone does not provide the inference server.

Install the camera client's additional HTTP dependency, then start the viewer:

```powershell
.\.venv\Scripts\python.exe -m pip install requests
.\.venv\Scripts\python.exe harness/live_camera.py --repo C:/medcareai/MedAiCarePlus
```

Replace the `--repo` path with your server checkout. The client checks `http://localhost:8765/health` and starts the `pill_live` container when the server is unavailable. On Windows, it also attempts to start Docker Desktop if needed. For an already running server, pass `--server http://HOST:8765`.

Other inputs:

```powershell
# Another webcam
.\.venv\Scripts\python.exe harness/live_camera.py --source 1

# A local recording
.\.venv\Scripts\python.exe harness/live_camera.py --source path/to/clip.mp4

# Reachy Mini's camera stream
.\.venv\Scripts\python.exe harness/live_camera.py --reachy reachy-mini.local
```

These examples use the default server checkout path; add `--repo` if yours differs. Reachy input requires the MedCare Reachy app to be running on the robot with camera streaming enabled. Inference runs on the laptop.

Press **Q** to quit, **S** to save a still, or **R** to reset the detector session. Use `--headless --seconds 10 --save results/panels/live_test.jpg` for a short capture without a window.

Depth and object visualization use local ONNX weights at `models/depth/model.onnx` and `models/objects/yolox_s.onnx`. Model weights are excluded from Git; obtain compatible files using the model documentation in the MedAiCarePlus checkout. See [`harness/live_server.py`](harness/live_server.py) for server configuration.

## Offline evaluation

The harness runs the external application's landmark, ownership, intake, and policy code. It uses the largest detected face as a stand-in for the verified patient. Input clips use `t_` and `f_` filename prefixes for taken and not-taken labels; the historical `1_a2` clip is treated as taken.

With the server checkout, its models, the Docker image, and your local dataset available, run this PowerShell example. Replace the three host paths with your own:

```powershell
docker run --rm `
  -v "C:/medcareai/MedAiCarePlus:/src:ro" `
  -v "C:/path/to/pillintakeai:/data:ro" `
  -v "C:/pilldetector:/work" `
  -w /work --entrypoint python medcareai2-app `
  -I -B /work/harness/run_intake_eval.py `
  --data /data --out /work/results/new_run --fps 15 --width 640 --workers 8

.\.venv\Scripts\python.exe harness/confusion.py results/new_run
```

Each run writes a `summary.json` and per-clip traces. The confusion script writes `confusion.json`. Exact reproduction also requires the external server revision and configuration recorded in the relevant report; a newer checkout may produce different results.

You can inspect the committed preprocessing results without running inference or obtaining the original videos:

```powershell
python harness/preprocess_compare.py
```

## Recorded results

The lighting evaluation contains **99 clips derived from 33 original gestures**: each original plus a dark and an over-exposed copy. There are 60 taken and 39 not-taken examples. A positive prediction means either an automatic log (`confirmed`) or a patient prompt (`uncertain`); a false prompt counts as an error.

| Evaluated configuration | Accuracy | Intakes alerted / 60 | False alerts / 39 | False automatic logs |
|---|---:|---:|---:|---:|
| Ownership-memory baseline (`P_baseline99`) | 52.5% | 37 | 24 | 0 |
| Mouth timing and covered-mouth rules (`S_mouth_covered99`) | 71.7% | 43 | 11 | 0 |
| Mouth rules with optional phone veto (`T_mouth_covered_phone_drop99`) | 73.7% | 43 | 9 | 0 |
| Adaptive patient crop, derived from `W0_baseline99` and `W1_crop99` | 77.8% | 49 | 11 | 0 |

The adaptive crop is selected when the patient's face is found in fewer than half of the samples from the first four seconds. Its 77.8% result combines the recorded baseline and crop runs; the selection rule was chosen after inspecting those experiments. Lighting copies are not independent gestures, and these numbers do not establish performance on new people or footage. Leave-one-gesture-out threshold selection for the mouth rules scored 70.7%.

These are gesture-detection experiments. A detected gesture does not establish that a pill was swallowed, and zero false automatic logs in these runs is not a guarantee on other footage. Patient masking did not consistently improve results; one tested mask configuration produced a false automatic log. Read the reports for configuration details and failure cases.

## Reports and project layout

| File or folder | Contents |
|---|---|
| [`REPORT.md`](REPORT.md) | Initial evaluation, depth and object experiments, ownership changes, and rerun notes |
| [`CHANGES_AND_IMPACT.md`](CHANGES_AND_IMPACT.md) | Measured effect of individual pipeline changes |
| [`RULES_AND_ACCURACY.md`](RULES_AND_ACCURACY.md) | Occlusion rules and their effect on decisions |
| [`CONFUSION_AND_LIGHTING.md`](CONFUSION_AND_LIGHTING.md) | Lighting evaluation, mouth rules, and threshold validation |
| [`PREPROCESSING.md`](PREPROCESSING.md) | Patient cropping, adaptive selection, and foreground masking experiments |
| [`DAVID_RESEARCH.md`](DAVID_RESEARCH.md) | DAViD depth, surface-normal, and matting probes |
| [`harness/`](harness/) | Live client/server, evaluation scripts, preprocessing tools, and diagnostic renderers |
| [`results/`](results/) | Saved traces, summaries, figures, stills, logs, and cached experimental mattes |
| [`requirements.txt`](requirements.txt) | Batch analyzer dependencies; not the external server environment |
| `test_*.py` | Batch analyzer regression tests |

The repository includes substantial evaluation artifacts. Original videos, model weights, virtual environments, generated Excel workbooks, and training outputs are excluded by [`.gitignore`](.gitignore). Historical reports contain paths and branch names from the machine used for each experiment; adjust those paths for your environment.
