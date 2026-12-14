
# ssh-bruteforce-detection

Code and data for the paper on SSH brute-force detection at a fixed false-alarm budget.

## Files
- 2_tu_sinh.py: synthetic generator and the 80-feature builder.
- 3_cowrie.py: Cowrie honeypot logs to features.
- 5_evasion.py: evasion data (slow and rotating-IP attacks).
- topic4_train_v5.py: training and evaluation pipeline (LightGBM, Isolation Forest, LR, Autoencoder).
- run_lab_eval.py: scores a login log with models trained on the synthetic data.
- lab_log_analysis.py: parses a raw sshd log, anonymises it, applies counting rules.
- lab_events_anonymized.csv: the scripted benign lab log (1,321 events, 7 IPs, anonymised).
- tu_sinh_feature_groups.json: feature groups and feature sets.

## Reproduce
pip install numpy pandas scikit-learn lightgbm
python 2_tu_sinh.py --days 14 --seed 42 --outdir out_tu_sinh
python run_lab_eval.py --train out_tu_sinh/tu_sinh_features.csv

## Notes
The lab log was scripted by the authors, so every event is benign by design. IPs and non-existent usernames are replaced by labels (IP-A..G, user01-04, unknown_NN). It supports false-alarm checks only, not recall estimates.
