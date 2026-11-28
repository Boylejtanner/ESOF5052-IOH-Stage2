# Results Summary

## Feature selection

The selected context adds eight ECG/ART measurements to five MAP-baseline values. The parameter definitions are in [selected_features.json](../configs/selected_features.json).

| Gradient-boosting inputs | Pooled validation AUROC | VitalDB to MOVER validation AUROC |
|---|---:|---:|
| Five MAP values | 0.8594 | 0.7972 |
| MAP plus three additions | 0.8684 | 0.7857 |
| MAP plus eight selected additions | 0.8817 | 0.8058 |
| Large set with smoother trees | 0.8864 | 0.8031 |

The compact set has hospital-identification AUROC 0.761, versus 0.991 for the large set. This favored the compact selection. Transfer superiority over MAP alone is not established by its confidence interval.

Evidence: `results/bshi_input_eda/` and the original single-signal screen in `results/independence/`.

## Final inputs

A Spearman correlation analysis on training windows found the 60-second MAP mean and minimum nearly interchangeable with current MAP (|rho| of 0.95 to 0.98 in both hospitals), and the 60-second MAP slope close to the ART slope. Removing them failed the non-inferiority check: pooled validation AUROC fell by 0.0021 when all three were removed, and the smaller removals lowered transfer AUROC or raised hospital identifiability. All 13 values are kept. The eight availability flags reduce to two, because the one-minute values are almost always present and the four five-minute ART values share one missingness mask. The network therefore receives 15 context inputs. Evidence: `results/bshi_input_eda/table_context_*.csv` and `final_context_decision.json`.

## Optimizer and neural experiments

AdamW was selected with beta2 0.95, learning rate 0.0011, weight decay 0.01, batch size 128, and cosine decay. Its two-seed mean validation AUPRC was 0.2540. Evidence: `results/train/sweep_trials.csv` and `lr_range.json`.

| Recorded six-epoch neural recipe | Validation AUROC | AUPRC |
|---|---:|---:|
| MAP context | 0.8693 | 0.2249 |
| ART-only | 0.8833 | 0.2620 |
| Waveform planes | 0.8725 | 0.2288 |
| Waveforms plus MAP | 0.8789 | 0.2548 |
| Timing and morphology | 0.8827 | 0.2577 |
| ECG, ART, PPG, and SQI | 0.8802 | 0.2530 |
| ECG, ART, and SQI | 0.8824 | 0.2588 |

These runs used the trial network and the 25-value context. The final network uses the 15-input context and adds a deeper context encoder, two shared layers, and hidden-layer heads: 2,957,463 parameters, training at about 2,500 windows/s with batch 128 on an RTX 3080 Ti (`results/final_network/`). It is verified on synthetic data and short smoke runs; its trained results come from `train_bshi.ipynb`.

See [report/main.tex](../report/main.tex) for cohort counts, methods, uncertainty intervals, figures, and interpretation.
