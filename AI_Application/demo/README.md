# Live demo: CFAR against our AI

`index.html` is one self-contained page. **Double-click it** (any modern browser, no internet, no Python, no PyTorch).

What it shows:
- **Three scenarios** (buttons at the top): 1 both find it, 2 only the AI finds it because of a ground echo (with an "Erase the ground-echo stripe" button that proves it), 3 only CFAR finds it. Each has a "why" panel with live numbers. The talk script is in `../docs/presentation_notes.md`.
- **Tracking over time** (second link at the top): Marwa's Kalman tracker follows a simulated drone through 150 maps, with CFAR points and with the AI's points **side by side on the same flight at the same time**, live plots and KPIs for each, and a table over 30 flights. `tracking_data.py` builds the flights and the table (4 minutes once, cached in `tracking_scores.json`); the tracker itself is ported to JavaScript in `engine.js` and was checked against `../tracker/` (identical on 600 maps).
- **Or pick a map** (real and simulated samples with known drone positions, a random real test map, or upload a radar-map image) and press **Run both detectors**.
- **CFAR** scans the map pixel by pixel. For each pixel it shows the pixel's brightness, the average of its surroundings, and whether the rule fires. Click any pixel to see its check.
- **Our AI** (the fine-tuned U-Net, `results/real/unet_C.pt`) is shown stage by stage: the filters of each layer, then one confidence value per pixel.
- Drones found, false alarms and the **measured time** of each detector on that map, with a verdict computed from those numbers.
- A comparison over all 1,272 real test maps (precomputed), and a live check over 80 maps inside the page.

The threshold of each detector is set so that about 1 in 1,000 empty pixels is a false alarm. You can set it on normal recordings or on all recordings (including the one with strong ground echoes), the two protocols of the report.

## Files
| File | What |
|---|---|
| `index.html` | The page (built; contains the model weights and the sample maps) |
| `template.html`, `engine.js` | Page source and the detection engine (CFAR + U-Net in JavaScript) |
| `build_demo.py` | Rebuilds `index.html` (needs `../data/real_test.npz` and `sim_drone.npz`; see `../real/README.md`) |
| `unet_numpy.py` | The trained U-Net in numpy, reading the `.pt` file without PyTorch |
| `check_demo.py` | Checks the numpy U-Net against the published results and the JavaScript against numpy |

## Limits
- Uploaded images are shrunk to 61 x 11 pixels with brightness mapped to 0-30 dB, so they are only an approximation, and there is no truth to score them against. Use "Save this map as image" to make a test image.
- The AI is about 30x slower than CFAR in the browser (about 50 ms against 1.5 ms). Both are far quicker than a radar needs.
- Single maps are anecdotes. Trust the benchmark table, not any one map.
