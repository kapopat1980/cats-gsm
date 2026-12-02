# Study F: GPS-to-cell geometry on real GSM logs

Uses the public logs of Oligeri et al. (https://github.com/cri-lab-hbku/gps-spoofing-detection-cellular, GPL-3.0). **Not redistributed here.**

1. `git clone https://github.com/cri-lab-hbku/gps-spoofing-detection-cellular` and unzip `Data.zip` into `data_oligeri/` (repo root).
2. From the repo root: `python -c "import sys; sys.path.insert(0,'study_f'); import study_f as S, pickle; pickle.dump({f:S.prepare(f) for f in S.FILES}, open('study_f/data5s.pkl','wb'))"`
3. `python study_f/study_f2.py` (prints Table 12; writes `study_f/resf.pkl`).

`results_study_f/study_f_results.json` holds the numbers reported in the paper (Tables 11-12 values are derived from the same data).
