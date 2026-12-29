# SCAN-IDS
Fully simulated CAN bus dataset: 500,000 frames, normal traffic and nine attack categories.
No third-party captures are included. Severity and ECU labels are deterministic lookups.

## Reproduce (Python 3.12)
    pip install -r requirements.txt
    python generate_scan_ids.py                  # writes data/scan_ids.csv, seed 42
    for s in checks dt rf xgb lgbm cat svm cnn ablation simple; do python evaluate.py --stage $s; done
    for m in dt rf lgbm xgb; do python evaluate.py --stage cv --model $m; done
    python evaluate.py --stage ttest
    python evaluate.py --stage figures           # needs rf, xgb, lgbm and cnn first

Long stages (cv, ttest, ablation) save progress and stop early; run them again until complete.
Delete results/ before a fresh run, because cached features and fold scores are reused.

## Columns
Timestamp_us, CAN_ID (hex), ECU, DLC, DATA0-DATA7 (decimal; empty beyond DLC),
Binary_Label, Flag (class), Severity.

## Limitations
Normal traffic is synthetic and was not compared with a real vehicle. Arbitration is not modelled.
