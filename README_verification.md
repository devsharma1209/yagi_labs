# Open-set user verification baselines (B0 / B1 / B2)

Repurposes the existing Apple Watch IMU age/gender pipeline (`apw_network.py`)
into an **open-set user authentication** task via metric learning. The task is
changed end-to-end: there is **no softmax-over-N classifier** — each window is
mapped to an embedding, and verification is "is this window within distance τ of
the enrolled owner's reference vector?", so impostors never seen in training can
be rejected.

## Task & constraints
- **Goal:** open-set verification — "is this window the enrolled owner?" — that
  rejects impostors never seen during training.
- **Supervision:** subject identity (the CSV file stem, e.g. `092-03`) replaces
  age/gender. No `subjects_age_gender.csv` dependency.
- **Split:** subject-disjoint from `split_ids.json` (train / val / test
  identities are disjoint people; test subjects are never trained on).
- **Magnetometer / heading / location excluded** (location-leak risk). Kept:
  userAcceleration, rotationRate, gravity, roll/pitch, and the existing derived
  channels. A runtime assert in `verification_data.py` guarantees no banned
  channel leaks in.
- **Single-session caveat** (printed in every eval header): recordings are one
  session per subject, so EER is a **within-session lower bound**;
  cross-session robustness is left for future work.

## Files
| File | Role |
|------|------|
| `verification_data.py` | Model-agnostic data layer: per-subject disk cache, subject split, **block-interleaved enroll/verify partition with no shared raw samples**, unsupervised activity clustering. |
| `verification_models.py` | B0 classical features, B1 `CNNEmbedding` (APW_Net encoder, heads stripped → 128-d L2 embedding), B2 `GRUEmbedding`, SupCon loss. |
| `verification_embed.py` | Builds `emb_by_subject` for B0/B1/B2. |
| `verification_eval.py` | The single shared harness: EER, FAR/FRR@EER, per-activity EER, rank-1, report. |
| `train_verification.py` | Trains B1/B2 with identity-balanced (P×K) SupCon batches. |
| `eval_verification.py` | Evaluation CLI for all three baselines. |
| `selftest_verification.py` | Synthetic end-to-end smoke test (no real data needed). |

## Enroll/verify partition (no raw-sample overlap)
Windows are 300 samples @ stride 150 (50 % overlap), so adjacent windows share
raw samples. Each subject's session is cut into contiguous blocks
(`--block_seconds`, default 120 s); whole blocks are assigned to enroll/verify
by a deterministic per-subject RNG at `--enroll_ratio`. Any window straddling an
enroll↔verify block boundary is **dropped**. Because `block_len > window`, this
guarantees the last enroll sample precedes the first verify sample at every
boundary → zero enroll/verify raw-sample overlap, while enrollment is still
spread across the whole session (multiple activity states).

## Activity states (required, unsupervised)
Per verify window we compute `[log1p(mean walking_act²), log1p(var ‖userAccel‖)]`
from the existing 0.5–2 Hz `walking_act` band, fit `KMeans(k=3)` (seeded), and
map clusters → **still / active / walking** by movement/cadence energy. EER is
reported overall and per state.

## Usage
```bash
# Train the main deep baseline (B1, CNN)
python train_verification.py --model b1 \
    --data_dirs /path/train /path/test --split_file split_ids.json \
    --cache_dir ./cache_verification --out ./checkpoints_verification/b1.pt \
    --epochs 50 --subjects_per_batch 16 --windows_per_subject 8 --device cuda

# Train B2 (GRU) — same loss/IO for an apples-to-apples comparison
python train_verification.py --model b2 --out ./checkpoints_verification/b2.pt ...

# Evaluate (caveat + EER + FAR/FRR@EER + per-activity EER + rank-1)
python eval_verification.py --model b0 --split test --cache_dir ./cache_verification \
    --data_dirs /path/train /path/test            # cosine AND one-class SVM
python eval_verification.py --model b1 --split test \
    --checkpoint ./checkpoints_verification/b1.pt --cache_dir ./cache_verification ...

# Validate the whole pipeline on synthetic data (no dataset required)
python selftest_verification.py
```

## Notes
- **Scales** to ~3 hr × 1099 subjects: each subject is streamed and cached to
  `<cache_dir>/<id>.npy`; embeddings are computed per subject and only the small
  embedding arrays are held in memory; channel stats are computed by streaming.
- **Deterministic:** all seeds, split sizes, block/activity/impostor RNG are
  fixed and logged.
- **Not tuned:** these are correct, runnable baselines — hyperparameters are
  left at sensible defaults per the brief.
