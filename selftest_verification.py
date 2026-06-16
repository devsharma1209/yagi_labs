"""
selftest_verification.py
========================
End-to-end smoke test on SYNTHETIC subjects (the real dataset cannot be shared).
It fabricates subject CSVs with the real schema, an identity-specific signal and
three activity regimes (still / active / walking), then exercises the whole
pipeline:

  1. data layer: cache, channel stats, enroll/verify partition, activity model
  2. *** asserts no enroll window shares a raw sample with any verify window ***
  3. B0 (cosine + one-class SVM), B1 (CNN), B2 (GRU) embeddings
  4. the shared eval harness (EER, per-activity EER, rank-1) + report

This validates wiring/correctness, not accuracy. Run: python selftest_verification.py
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from apw_network import FEATURES, WINDOW_SAMPLES
from verification_data import VerificationData
from verification_embed import (
    compute_b0_embeddings, compute_deep_embeddings, fit_b0_scaler,
)
from verification_eval import (
    CosineScorer, OCSVMScorer, run_verification, format_report,
)

FS = 20


def make_subject(seed: int, n_sec: int = 420) -> pd.DataFrame:
    """Synthetic (T, 11) recording with identity signal + 3 activity regimes."""
    rng = np.random.default_rng(seed)
    T = n_sec * FS
    t = np.arange(T) / FS
    # identity-specific slow oscillation frequency + phase
    f_id = 0.05 + 0.02 * (seed % 7)
    phase = rng.uniform(0, 2 * np.pi)
    ident = np.sin(2 * np.pi * f_id * t + phase)

    data = np.zeros((T, len(FEATURES)), dtype=np.float32)
    third = T // 3
    for c in range(len(FEATURES)):
        base = 0.02 * rng.standard_normal(T)
        # identity contribution (per-channel scaled) — persists across regimes
        base += 0.15 * ident * (0.5 + 0.1 * c)
        data[:, c] = base
    # activity regimes injected into userAccel channels (idx 0..2)
    # still: low noise (already). active: broadband burst. walking: 1.5 Hz cadence.
    for c in range(3):
        data[third:2 * third, c] += 0.3 * rng.standard_normal(third)            # active
        data[2 * third:, c] += 0.4 * np.sin(2 * np.pi * 1.5 * t[2 * third:])    # walking
    # gravity channels (idx 6..8) ~ constant posture with subject offset
    for c in (6, 7, 8):
        data[:, c] += 0.5 + 0.05 * (seed % 5)

    return pd.DataFrame(data, columns=FEATURES)


def assert_no_overlap(data: VerificationData, sid: str):
    part = data.partition(sid)
    enroll_samples = set()
    for s in part.enroll_starts:
        enroll_samples.update(range(int(s), int(s) + WINDOW_SAMPLES))
    for s in part.verify_starts:
        vs = set(range(int(s), int(s) + WINDOW_SAMPLES))
        assert not (vs & enroll_samples), (
            f"enroll/verify raw-sample overlap for {sid} at verify start {s}")
    return part


def main():
    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")
    log = logging.getLogger("selftest")
    np.random.seed(0)

    tmp = Path(tempfile.mkdtemp(prefix="verif_selftest_"))
    csv_dir = tmp / "csvs"
    csv_dir.mkdir()
    cache_dir = tmp / "cache"

    # 12 subjects: 6 train, 2 val, 4 test
    ids = [f"S{i:02d}" for i in range(12)]
    for i, sid in enumerate(ids):
        make_subject(seed=100 + i).to_csv(csv_dir / f"{sid}.csv", index=False)
    split = {"train_ids": ids[:6], "validation_ids": ids[6:8], "test_ids": ids[8:]}
    split_file = tmp / "split_ids.json"
    split_file.write_text(json.dumps(split, indent=2))

    data = VerificationData(cache_dir=cache_dir, split_file=split_file,
                            data_dirs=[csv_dir], seed=42,
                            block_seconds=20.0)   # small blocks for the short test

    log.info("=== caching ===")
    train_ids = data.prepare_cache(split["train_ids"])
    test_ids = data.prepare_cache(split["test_ids"])
    data.fit_channel_stats(train_ids)

    log.info("=== enroll/verify no-overlap assertion ===")
    for sid in test_ids:
        part = assert_no_overlap(data, sid)
        log.info("  %s: enroll=%d verify=%d dropped=%d (no overlap OK)",
                 sid, len(part.enroll_starts), len(part.verify_starts), part.n_dropped)

    log.info("=== activity clustering ===")
    data.fit_activity(test_ids)

    cfg = {"split": "test", "seed": 42, "n_subjects": len(test_ids),
           "impostors_per_user": 500, "rank1_max_attempts": 1000}

    # B0
    log.info("=== B0 (classical) ===")
    scaler = fit_b0_scaler(data, train_ids, seed=42)
    emb0 = compute_b0_embeddings(data, test_ids, scaler)
    r0 = [run_verification(emb0, s, seed=42, impostors_per_user=500,
                           rank1_max_attempts=1000)
          for s in (CosineScorer(), OCSVMScorer(nu=0.2))]
    print(format_report("b0", r0, cfg))

    # B1 / B2
    import torch
    from verification_models import build_model
    for name in ("b1", "b2"):
        log.info("=== %s (deep, 2 quick epochs) ===", name.upper())
        model = build_model(name, hidden_size=64, embed_dim=32)
        _quick_train(model, data, train_ids)
        emb = compute_deep_embeddings(model, data, test_ids, torch.device("cpu"), 128)
        r = run_verification(emb, CosineScorer(), seed=42,
                             impostors_per_user=500, rank1_max_attempts=1000)
        print(format_report(name, [r], cfg))

    log.info("ALL CHECKS PASSED. (synthetic data → numbers are not meaningful)")


def _quick_train(model, data, train_ids, steps: int = 30):
    """A couple dozen SupCon steps just to confirm the train path runs."""
    import torch
    from torch.optim import AdamW
    from verification_models import SupConLoss
    from train_verification import WindowDataset, IdentityBalancedBatchSampler, collate
    from torch.utils.data import DataLoader
    ds = WindowDataset(data, train_ids)
    sampler = IdentityBalancedBatchSampler(ds, subjects_per_batch=4,
                                           windows_per_subject=4,
                                           num_batches=steps, seed=42)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate)
    opt = AdamW(model.parameters(), lr=1e-3)
    loss_fn = SupConLoss(0.1)
    model.train()
    for x, y in loader:
        loss = loss_fn(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()


if __name__ == "__main__":
    main()
