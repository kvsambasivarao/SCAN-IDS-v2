# SCAN-IDS v2

A fully simulated CAN bus intrusion detection dataset of 500,000 frames, with the code to generate and evaluate it.

**Dataset download:** [Zenodo DOI]

## Classes
| Class | Frames | Severity |
|---|---|---|
| Normal | 250,000 | Low |
| DoS | 30,000 | Critical |
| Fuzzy | 30,000 | Medium |
| Replay | 30,000 | Medium |
| RPM spoofing | 30,000 | High |
| Gear spoofing | 30,000 | Critical |
| Brake spoofing | 25,000 | Critical |
| Steering spoofing | 25,000 | Critical |
| Speed spoofing | 25,000 | High |
| Sensor flooding | 25,000 | High |

## Columns
`Timestamp_us`, `CAN_ID` (hex), `ECU`, `DLC`, `DATA0`–`DATA7` (decimal; empty beyond DLC), `Binary_Label`, `Flag` (class), `Severity`

## Reproduce (Python 3.12)
Run in a bash shell:

```bash
pip install -r requirements.txt
rm -rf results
python generate_scan_ids.py      # writes data/scan_ids.csv (seed 42)
for s in checks dt rf xgb lgbm cat svm cnn ablation simple; do python evaluate.py --stage $s; done
for m in dt rf lgbm xgb; do python evaluate.py --stage cv --model $m; done
python evaluate.py --stage ttest
python evaluate.py --stage figures
```

The `cv`, `ttest` and `ablation` stages may stop early after saving progress. Run them again until complete.

## Hold-out results (packet-level features)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| LightGBM | 90.4% | 0.854 |
| XGBoost | 90.5% | 0.853 |
| CatBoost | 90.1% | 0.848 |
| Random Forest | 77.6% | 0.846 |
| Decision Tree | 67.0% | 0.822 |

## Limitations
- Normal and attack traffic are synthetic and have not been validated against a real vehicle.
- Bus arbitration and collisions are not modelled.
- Severity and ECU labels are rule-based lookups, not independent measurements.
- Many test frames are identical in content to training frames, which raises hold-out scores.

## Licence
Dataset: CC BY-NC 4.0. 

## Author
K. V. Sambasiva Rao 
