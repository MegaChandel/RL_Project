# RAPTOR-VLA Code Folder

This folder reconstructs the full course-project code pipeline from the notebooks and PPT into standalone Python scripts.

Run everything from this `code/` directory.

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Run Order

1. Generate the semantic brief and risk figure:

```bash
python3 semantic_engine.py
```

2. Train models.
   The default preset is `quick_debug` for short smoke runs.

```bash
python3 train_suite.py
python3 train_suite.py --preset full_ppt
```

3. Evaluate trained models and export comparison figures plus metrics files:

```bash
python3 evaluate_suite.py
```

4. Render the PPO-VLA cinematic video:

```bash
python3 render_video.py
```

5. Build the final dashboard:

```bash
python3 dashboard.py
```

## Outputs

Artifacts are written to `artifacts/`:

- `world_brief.json`
- `logs/`
- `models/`
- `metrics/metrics.json`
- `metrics/metrics.csv`
- `figures/`
- `videos/vla_drone_cinematic.mp4`

## Notes

- `full_ppt` matches the intended 300k-step experiment setting from the presentation.
- `quick_debug` is the safe default so the scripts stay runnable on limited hardware.
- The environment uses the upgraded 20-D observation space, realistic quadcopter visuals, and the master notebook's analytical semantic risk shaping.
