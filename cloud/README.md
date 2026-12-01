# Cloud training (Kaggle / Colab)

One script, `cloud/run.sh`, does everything: installs the locked environment with `uv` (Python 3.14, torch 2.11.0+cu128 on Linux),
verifies the frozen folds against `train.csv` by SHA-256, benchmarks the GPU once (`model.bench compute`), then runs a queue.
Every fold writes `checkpoint_last.pt` each epoch; re-running the same command resumes where it stopped and skips finished folds.

Two environment variables:
- `REWARD_DATA_DIR`: competition files (`train/`, `test/`, `train.csv`, `sample_submission.csv`).
- `REWARD_ARTIFACTS_DIR`: persistent outputs (runs, features, benchmarks). Put it on storage that survives the session.

Credentials are never read by the code. Authenticate git/Kaggle yourself (e.g. Colab secrets or the Kaggle UI); do not paste tokens
into notebooks that get committed.

## Kaggle notebook (GPU, Internet on, competition data attached)
```bash
!git clone --branch alexandra/morphology-aware https://github.com/carruc/reward-lacking.git
%cd reward-lacking
!REWARD_DATA_DIR=/kaggle/input/an2dl2627 REWARD_ARTIFACTS_DIR=/kaggle/working/artifacts bash cloud/run.sh queues/s1b_cloud_screen.json --only b01_convnext_base
```
Kaggle sessions end after ~12 h: save `/kaggle/working/artifacts` as a notebook output / dataset version, and copy it back to
`REWARD_ARTIFACTS_DIR` in the next session to resume. Kaggle has 4 CPUs: for A02 use `"aux_mode": "cached"` (see below).

## Colab (GPU runtime)
```python
from google.colab import drive; drive.mount("/content/drive")
```
```bash
!git clone --branch alexandra/morphology-aware https://github.com/carruc/reward-lacking.git /content/reward-lacking
%cd /content/reward-lacking
# copy or download the competition files to /content/data once (e.g. kagglehub with your own credentials)
!REWARD_DATA_DIR=/content/data REWARD_ARTIFACTS_DIR=/content/drive/MyDrive/reward-lacking/artifacts bash cloud/run.sh queues/s1b_cloud_screen.json
```
Artifacts on Drive survive disconnects; re-run the last cell to resume.

## After training
```bash
uv run python -m model.submit predict --runs <name>               # 5-fold, 8-view TTA -> <runs>/<name>/test_probs.csv
uv run python -m model.ensemble --runs <name1> <name2> --name ens_v1
uv run python -m model.submit write --probs ens_v1 --out "$REWARD_ARTIFACTS_DIR/submissions/ens_v1.csv"
```

## Data-pipeline note
Measured on 8 M4 Pro cores: 346 img/s with robust augmentation; 200 img/s when morphology features are recomputed per augmented image
(`aux_mode` `hybrid`/`online`). On a fast GPU with 2-4 CPUs the online modes can starve the GPU; `cached` uses the features of the
original image, which are exactly valid under flips and 90-degree rotations and approximate under photometric augmentation.
