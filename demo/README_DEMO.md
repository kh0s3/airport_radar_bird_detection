# Classroom Live Demo: Airport Perimeter Radar

An interactive Streamlit app that runs the complete project pipeline live: raw 77 GHz STFT power → computer-vision enhancement → fine-tuned ResNet50 → kNN unknown-object gate → airport deterrent action.

## Launch

Windows Application Control blocks the `.exe` launchers inside `.venv`, so Streamlit is always started as a Python module.

| How | Command |
|---|---|
| One click | double-click **`demo\run_demo.bat`** (opens the browser after ~8 s) |
| From the project root | `.venv\Scripts\python -m streamlit run demo\app_demo.py` |
| From inside `demo\` | `..\.venv\Scripts\python -m streamlit run app_demo.py` |

Then open **http://127.0.0.1:8501**. Stop with `Ctrl+C` in the console. The first page load takes about 5 s (models load once, then switching samples takes milliseconds).

Requirements: the project's `.venv` and the checkpoints in `saved_models/` (`resnet50_finetuned.pth`, `baseline_cnn.pth`, `phase3/S3.pth`, `anomaly_knn.pt`). **Offline and local only:** `.streamlit/config.toml` binds the server to `127.0.0.1` (no network URL is exposed), turns off usage statistics, runs Streamlit headless (no first-run e-mail prompt) and disables the file watcher, which is known to crash on PyTorch modules. The app has **two modes only**, curated unseen radar samples and the live dual-bird merger, and no file upload, so the classroom demo stays on validated radar returns.

## Folder

| File | Purpose |
|---|---|
| `app_demo.py` | the Streamlit app |
| `demo_core.py` | model loading, preprocessing and decision logic (same pipeline as `src/evaluate.py`) |
| `samples/` | 10 curated unseen samples (raw 128 × 49 STFT power + metadata, 233 KB in total) and `manifest.json` |
| `export_samples.py` | regenerates `samples/` from the processed dataset with explicit selection rules |
| `test_demo.py` | automated test: every scenario and control, run from the repo root **and** from `demo/`, plus real servers (health check, loopback-only binding) |
| `run_demo.bat` | one-click Windows launcher |

## What the screen shows

1. **Action banner**: the final decision and the airport action, colour-coded *and* written out:
   - **BIRD / FLOCK DETECTED**: trigger acoustic bird cannons and runway strobe deterrents
   - **DRONE INCURSION DETECTED**: alert airport perimeter security and the counter-UAS team
   - **STATIC / TRASH CLUTTER**: suppress the false alarm, no deterrent action
   - **UNKNOWN ANOMALY FLAGGED**: unrecognised perimeter signature, dispatch a visual / camera inspection

   The small line underneath says which stage decided and what the classifier alone would have said.
2. **Computer-vision preprocessing**: raw dB spectrogram vs. log / gamma / alpha-enhanced spectrogram, and their pixel histograms.
3. **Prediction and unknown-object gate**: ResNet50 class probabilities, the kNN anomaly score against τ = 0.01575, and the probabilities of the baseline CNN and the S3 CNN for comparison.
4. **Moving-target test**: P(drone) of all three models when the input is shifted from −8 to +8 m/s.

## Suggested classroom script (≈ 5 minutes)

| # | Sidebar | What to say |
|---|---|---|
| 1 | *Single seagull* | One narrow body line at flight speed; enhancement pushes the noise floor down (histogram). → **BIRD** |
| 2 | *Single pigeon* | Faster wing beat: wider wing-tip velocity spread around the body line. → **BIRD** |
| 3 | *Real mixed bird flock* | A real recording of several gulls in one radar cell: overlapping body lines. → **BIRD / FLOCK** |
| 4 | Mode *Live dual-bird merger* | Our flock synthesiser live: move the Doppler offset, time offset and α sliders. The classifier keeps saying *bird*. With some settings the unknown gate fires: its S3 feature space never saw synthetic overlays (the app explains this). |
| 5 | *Commercial drone (hovering)*, then move **Add radial velocity** to ±4 / ±8 m/s | Rotor blade flashes. Panel 4: the S3 model (orange) drops from 100% to ~10% as soon as the drone moves, a shortcut it learned from hovering drones; the fine-tuned ResNet50 (navy) stays above 90%. → **DRONE** at every speed |
| 6 | *Second drone type* | Different airframe, same decision. |
| 7 | *Static perimeter clutter*, *Wind-blown trash* | No micro-motion / irregular smear. → **CLUTTER**, no action |
| 8 | *Unseen object: running person* | No person was ever in the training data; the kNN score is far above τ. → **UNKNOWN**, camera check |
| 9 | *Unseen object: walking person (missed)* | Honest limitation: the gate catches 41% of people; this one passes as a bird. |

## The samples

All samples come from data the models never trained on. Selection rules (in `export_samples.py`): typical-SNR samples the final pipeline gets right; for the drone, the test drone with the largest gap between ResNet50 and S3 across shifts (a curated illustration of the measured effect, see README §7.4); for people, one flagged runner and one missed walker.

| File | Ground truth | Split | Pipeline decision |
|---|---|---|---|
| `01_seagull.npz` | seagull | test | bird |
| `02_pigeon.npz` | pigeon | validation | bird |
| `03_black_headed_gull.npz` | black-headed gull | test | bird |
| `04_flock.npz` | seagull + black-headed gull (real flock) | test | bird |
| `05_drone_hover.npz` | D2 DJI Mavic 2 Pro | test | drone |
| `06_drone_2.npz` | D1 DJI Matrice 200 V2 | test | drone |
| `07_clutter_reflector.npz` | corner reflector | test | clutter |
| `08_trash.npz` | simulated wind-blown trash | validation | clutter |
| `09_human_run.npz` | running person | unseen (anomaly) | **unknown** |
| `10_human_walk_missed.npz` | walking person | unseen (anomaly) | bird (missed) |

## Test it without a browser

```bash
.venv\Scripts\python demo\test_demo.py
```
Runs every scenario and control from both working directories, checks that only the two modes exist, and starts two real servers (health check + listening on 127.0.0.1 only); ends with `DEMO VERIFIED`.
