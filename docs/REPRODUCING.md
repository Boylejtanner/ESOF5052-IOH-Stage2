# Reproducing the Work

## Setup

Use Python 3.12 and run from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r environment\requirements-training.txt
$env:PYTHONPATH = "$PWD\notebooks"
$env:OMP_NUM_THREADS = "4"
```

Use `requirements-gpu.txt` instead for the recorded CUDA 12.6 setup. Spark is optional and needs `requirements-spark.txt` plus Java 17. Keep machine addresses and credentials local.

## Without clinical data

```powershell
.\.venv\Scripts\python.exe scripts\review_results.py
.\.venv\Scripts\python.exe scripts\run_submission_checks.py
```

These show saved aggregate results and run synthetic checks. They do not download data or train on the clinical cohort.

## With authorized local data

Follow [DATA_ACCESS.md](DATA_ACCESS.md), start Jupyter, and select the project `.venv` kernel. Run setup cells before processing cells.

| Order | Notebook | Purpose |
|---|---|---|
| 1 | `00_environment_check.ipynb` | Check the Python environment. |
| 2 | `01-vitaldbaccess.ipynb` | Select the VitalDB cohort. |
| 3 | `vitaldbwaveformdownload.ipynb`, `mover_cohort_builder.ipynb` | Retrieve or decode the two datasets. |
| 4 | `labels_and_baseline.ipynb` | Create forecasting labels and the MAP baseline. |
| 5 | `beats_extraction.ipynb` | Extract beats, morphology, and quality. |
| 6 | `bshi_build.ipynb` | Build the image inputs and check their values. |
| 7 | `eda_report.ipynb`, `independence_study.ipynb` | Reproduce cohort and single-signal analyses. |
| 8 | `train_bshi.ipynb` | Train, evaluate, and save the final network under one of three protocols. |
| 9 | `spark_cluster.ipynb` | Run optional processing/replay benchmarks. |

Bulk download/processing flags are disabled by default in `configs/hemodynamics.json`. Review disk space and pilot results before enabling them.

## Training the final network

Build the final context once, then use the training notebook:

```powershell
.\.venv\Scripts\python.exe -m hemodynamics.bshi_context --root "$PWD"
```

The notebook's Settings cell is the only cell to edit:

| Setting | Options |
|---|---|
| `PROTOCOL` | `pooled`, `vitaldb_to_mover`, `mover_to_vitaldb` |
| `INPUT_RECIPE` | `ea_ind` (final, ECG + ART), `eap_ind` (PPG ablation, needs `WINDOWS = 'full'`), `map_only` |
| `CONTEXT` | `v2` (15 inputs), `legacy25` (context of the recorded trials) |
| `WINDOWS` | `core` (all ECG + ART windows), `full` (windows with PPG) |
| `TASKS` | `multitask`, `event_only` (classification-only ablation) |
| `EPOCHS`, `SEED`, `HISTORY_DROPOUT` | upper epoch limit, random seed, share of training windows without five-minute history |
| `RESUME`, `RUN_NAME` | continue a paused run, or name a run |
| `BUILD_STORE` | build the 5.6 GB core-window supplement once |
| `SMOKE` | two short epochs on the sweep subset, never touching test windows |
| `RUN_TEST`, `ALLOW_REPEAT_TEST` | the single guarded test evaluation |

Training writes `models/<run>/last.pt` after every epoch, so an interrupt loses at most the current epoch. Live progress is in `models/<run>/live/progress.html`.

The context correlation analysis that chose the final inputs uses training and validation windows only:

```powershell
.\.venv\Scripts\python.exe -m hemodynamics.context_correlation --root "$PWD"
```

The multiscale feature comparison can be run after the native feature store exists:

```powershell
.\.venv\Scripts\python.exe -m hemodynamics.bshi_input_eda --root "$PWD" --bootstrap 200
```

Run this in a separate experiment copy: the command refuses to overwrite the existing `results/bshi_input_eda` directory. Keep the committed results and do not reuse historical test outcomes for tuning.

For all unit tests, use `python -m unittest discover -s notebooks\hemodynamics -p "test_*.py"` with the project interpreter and `PYTHONPATH` above. Some checks require optional data or Spark.

The [report source](../report/main.tex) is self-contained and can be uploaded to Overleaf as `main.tex`.
