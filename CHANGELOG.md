# Changelog
## 1.4.0 (2026-12-02)
- Added CATS-LLR, a learned sequential likelihood-ratio cell test (`study_f/study_f_llr.py`, `results_study_f_llr/`): leave-one-log-out evaluation on the Doha logs against the fixed rule and the centroid test. Run with `H1="(300,3000)" DR=2 TG=1.1 python3 study_f_llr.py` after `study_f.py` has created `data5s.pkl` (path edited in the script header). Files named with other H1/DR/TG values are the robustness checks (coarser threshold grid).
- Added Study F2 (`study_f2/analyze_phone_logs.py`, `results_study_f2/`): cell-sentinel feasibility check on own LTE phone logs (one parked night, three drives). Raw logs are not published because they contain locations.
## 1.3.0 (2026-11-29)
- Added Study F (`study_f/`, `results_study_f/`): real GSM logs check of the serving-cell rule and comparison with a neighbour-cell centroid test.
## 1.2.0 (2026-11-25)
- Added robustness checks: 15 s resampling diagnostic, tuned D3-DR baseline, armed-mode stress tests (`diag/`).
- Added `exp_real_tuned.py`, Kaggle notebook and `results_real/tuned_driving.json` (tuned D3-DR on 100 Porto routes).
- `world.py`: radio and thief-speed parameters exposed (defaults unchanged).
## 1.1.0 (2026-11-24)
- Real-route study on Porto taxi trajectories.
## 1.0.0
- Synthetic study.
