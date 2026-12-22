# Drone detection in radar range-Doppler maps (AII452)

A small U-Net finds drones in 11 x 61 range-Doppler maps. It is trained on simulated maps and fine-tuned on **real** radar recordings
(RDRD, Universidad Politecnica de Madrid, CC BY 4.0), and compared with the classical CA-CFAR detector. A Kalman tracker then follows a drone over time.
A browser demo runs both detectors side by side. Full explanation, results and code description: **[AII452_Final_Report.pdf](AII452_Final_Report.pdf)**.

**Team:** Abdullah Arif (data, simulator, detectors, evaluation, demo), Marwa Mursi (Kalman tracker), Jasim Aboulabdeh and Qasim Mohammad
(first, simulated-FM version of the project; see the report).

**Result in one line** (detection rate at 1 false alarm per 1,000 cells, real test recordings): CFAR 83%, AI 89% in normal conditions;
with a strong ground-clutter recording included, CFAR 2% and the AI (simulation + fine-tuning) 80%.

## Requirements
Python 3.10+, `pip install numpy scipy matplotlib pytest` (see `AI_Application/requirements.txt`), and `torch` only for training (a laptop CPU is enough for the quick check; a GPU for the full run).

## Run
```bash
git clone https://github.com/AbdullahArif04/ai-drone-detection.git
cd ai-drone-detection/AI_Application
python3 -m pytest real/tests tracker/tests -q            # 18 tests
# 1. the live demo: double-click demo/index.html (any browser; no Python, no internet)
# 2. the tracker results (about 2 min):
cd tracker && python3 evaluate_tracker.py && cd ..       # writes results/tracker/
# 3. rebuild the data and retrain (optional; the real-data files and trained models are already included):
cd real
python3 sim_drone.py --n 20000 --seed 1                  # simulated maps -> ../data/sim_drone.npz (about 50 MB)
python3 train.py --quick                                 # 2 epochs each, checks that everything runs (needs torch)
python3 train.py                                         # full training of A, B and C and the CFAR comparison -> ../results/real/
```
To rebuild the real-data files from the original recordings, see `AI_Application/real/README.md` (download link and `real_data.py`).
The comparison tables in the report are in `results/real/results.json`.

## What is where
```
AI_Application/real/      simulator (sim_drone.py), real-data loader (real_data.py), CFAR and scoring (evaluate_real.py), U-Net training (train.py)
AI_Application/tracker/   Kalman tracker for a drone over time (Marwa)
AI_Application/demo/      browser demo (index.html) and the scripts that build it
AI_Application/data/      real_train / real_val / real_test .npz (derived from RDRD, CC BY 4.0)
AI_Application/results/   trained models unet_A / unet_B / unet_C (C is the final model) and results.json
```
Data: Real Doppler RAD-DAR database (RDRD), Universidad Politecnica de Madrid, CC BY 4.0, https://www.kaggle.com/datasets/iroldan/real-doppler-raddar-database
