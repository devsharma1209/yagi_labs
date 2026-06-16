"""
verification_embed.py
=====================
Turns the model-agnostic data layer + a model into the
`emb_by_subject` dict consumed by verification_eval.run_verification.

For every subject we produce its enrollment-window embeddings, its
verification-window embeddings, and the activity state of each verification
window (so the eval harness can break EER down by still/active/walking).

Three producers:
  * compute_deep_embeddings  — B1 (CNN) / B2 (GRU): forward windows through the net
  * fit_b0_scaler            — fit a StandardScaler on TRAIN classical features
  * compute_b0_embeddings    — B0: standardised hand-crafted features as "embeddings"

Embeddings are computed per subject and only the (small) embedding arrays are
kept in memory, so this scales to ~3 hr x 1099 subjects.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence

import numpy as np

from verification_data import VerificationData
from verification_models import classical_window_features

log = logging.getLogger("verification.embed")


def _batched(arr: np.ndarray, n: int):
    for i in range(0, len(arr), n):
        yield arr[i:i + n]


def compute_deep_embeddings(model, data: VerificationData, sids: Sequence[str],
                            device, batch_size: int = 256) -> Dict[str, dict]:
    """B1/B2: forward enroll+verify windows through the network."""
    import torch
    model.eval()
    out: Dict[str, dict] = {}
    with torch.no_grad():
        for sid in sids:
            part = data.partition(sid)
            entry: Dict[str, np.ndarray] = {}
            for role, starts in (("enroll", part.enroll_starts),
                                 ("verify", part.verify_starts)):
                chunks = []
                for cs in _batched(starts, batch_size):
                    w = data.get_windows(sid, cs)
                    z = model(torch.from_numpy(w).to(device)).cpu().numpy()
                    chunks.append(z)
                entry[role] = (np.concatenate(chunks, axis=0) if chunks
                               else np.zeros((0, getattr(model, "embed_dim", 128)),
                                             dtype=np.float32))
            entry["verify_activity"] = data.activity_labels(sid, part.verify_starts)
            out[sid] = entry
    return out


def fit_b0_scaler(data: VerificationData, train_ids: Sequence[str],
                  max_windows: int = 50_000, seed: int = 42):
    """Fit a StandardScaler on classical features sampled from TRAIN subjects."""
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    feats = []
    n = 0
    for sid in train_ids:
        starts = data.starts(sid)
        if len(starts) == 0:
            continue
        # subsample windows per subject to bound cost
        take = min(len(starts), max(8, max_windows // max(1, len(train_ids))))
        sel = rng.choice(len(starts), size=take, replace=False)
        w = data.get_windows(sid, np.sort(starts[sel]))
        feats.append(classical_window_features(w))
        n += take
        if n >= max_windows:
            break
    F = np.concatenate(feats, axis=0)
    scaler = StandardScaler().fit(F)
    log.info("B0 scaler fit on %d windows (%d features).", len(F), F.shape[1])
    return scaler


def compute_b0_embeddings(data: VerificationData, sids: Sequence[str],
                          scaler) -> Dict[str, dict]:
    """B0: standardised hand-crafted feature vectors act as the embeddings."""
    out: Dict[str, dict] = {}
    for sid in sids:
        part = data.partition(sid)
        entry: Dict[str, np.ndarray] = {}
        for role, starts in (("enroll", part.enroll_starts),
                             ("verify", part.verify_starts)):
            if len(starts) == 0:
                entry[role] = np.zeros((0, scaler.mean_.shape[0]), dtype=np.float32)
                continue
            w = data.get_windows(sid, starts)
            entry[role] = scaler.transform(classical_window_features(w)).astype(np.float32)
        entry["verify_activity"] = data.activity_labels(sid, part.verify_starts)
        out[sid] = entry
    return out
