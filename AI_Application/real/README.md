# Drone detection with real radar data

Detects drones in range-Doppler maps (11 range x 61 Doppler cells). Uses real radar data, as the
course requires. The project first used simulated FM radar; it moved to real drone data in December.

**Real data:** Real Doppler RAD-DAR database (Universidad Politecnica de Madrid), CC BY 4.0,
<https://www.kaggle.com/datasets/iroldan/real-doppler-raddar-database>. Cite it in the report and slides.

## Steps

Run from this folder.

```bash
mkdir -p ../data
curl -L -o ../data/rdrd.zip https://www.kaggle.com/api/v1/datasets/download/iroldan/real-doppler-raddar-database
python sim_drone.py --n 20000 --seed 1     # simulated maps  -> ../data/sim_drone.npz
python real_data.py                        # real maps       -> ../data/real_{train,val,test}.npz
python -m pytest tests -q
python train.py                            # needs torch; or run train_colab.ipynb on Colab
```

The three real-data files (`../data/real_{train,val,test}.npz`) are already in this repository, so only the simulator output (`sim_drone.npz`, about 50 MB, made in a minute from a fixed seed) and the download are needed to rebuild everything from scratch.

## Experiment

Same small U-Net, trained three ways: simulation only, real only, simulation then fine-tuned on real.
All are compared with CA-CFAR on the same real test maps (5 recording sessions never used in training)
and on simulated test maps. Scores: detection probability at a fixed false-alarm probability per cell.

## Say these in the report

- The real data was made for classification. The target position is **derived**: the strongest cell near the
  patch centre. Patches without a clear central target are dropped (93 of 5065).
- Patches are shifted at random so the position cannot be memorised.
- The real targets are strong, so **noise is added** to bring them to 6-22 dB. The results are for
  real targets and background with partly added noise.
- The simulator's clutter strength was set using the background of the real **training** maps. So the
  "simulation only" model is not completely blind to real data.
- Test session 13-48 has a strong static ground-clutter ridge (up to 55 dB over the median) that no
  training or simulated map has. Results are given with and without it; it stays in the test set.
- The simulator copies the map format, not the physics of that radar.
- A target found by the labelling rule is by construction a visible one; very weak drones are not tested.
