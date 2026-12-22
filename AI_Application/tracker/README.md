# Drone tracker (Marwa)
Follows a drone over time in range-Doppler maps with a Kalman filter (state: range and range rate).

moving drone (`drone_sequence.py`) -> CFAR points (`detections.py`) -> `tracker.py` + `range_doppler_kalman.py`

```bash
python3 -m pytest "AI_Application/tracker/tests" -q          # 14 tests
python3 "AI_Application/tracker/evaluate_tracker.py"         # about 2 minutes, table and picture
```
Needs numpy, scipy, matplotlib, pytest. Results: `AI_Application/results/tracker/`.

Limits: the sequences are SIMULATED (the real RDRD maps are single snapshots), with one slow drone (under 1 m/s)
because a map covers only 9.7 m. Cell sizes come from MDPI Electronics 2025, 14(24), 4831, Table 2.
The signal code comes from `real/sim_drone.py` and the CFAR scores from `real/evaluate_real.py`.
