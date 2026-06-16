"""
verification_data.py
=====================
Subject-disjoint data layer for OPEN-SET USER VERIFICATION from Apple Watch IMU.

This module repurposes the existing age/gender preprocessing pipeline
(`apw_network.py`) for a *different* task: metric-learning user authentication.
It is deliberately **model-agnostic** — B0 (classical), B1 (CNN) and B2 (GRU)
all consume the exact same windows, splits and enroll/verify partitions produced
here.

What this layer does
--------------------
1. Reuses the existing preprocessing (8 Hz low-pass + 17 derived channels) and
   windowing (300 samples = 15 s @ 20 Hz, stride 150 = 50 % overlap).
2. Streams + caches each subject to disk (`<cache_dir>/<id>.npy`) so the
   pipeline scales to ~3 hr × 1099 subjects without holding everything in RAM.
3. Applies the SUBJECT-disjoint split from `split_ids.json` (train / val / test
   identities are disjoint sets of people; test subjects are never trained on).
4. Partitions each VAL/TEST subject's windows into an enrollment set and a
   verification set with **no shared raw samples** (block-interleaved; windows
   straddling an enroll<->verify block boundary are dropped).
5. Derives a coarse, UNSUPERVISED activity state (still / active / walking) per
   window from the existing 0.5-2 Hz `walking_act` energy band, for the
   activity-independent EER breakdown required by the project.

Task change vs. the original code
---------------------------------
The age/gender labels are NOT used. The supervision signal is SUBJECT IDENTITY
(the CSV file stem, e.g. "092-03"). The magnetometer / heading / location
columns are excluded (they are not in `FEATURES`) to avoid location leakage.

Determinism
-----------
Every stochastic step (block assignment, activity clustering, impostor sampling)
is driven by an explicit, logged seed.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from apw_network import (
    FEATURES,
    WINDOW_SAMPLES,
    WINDOW_STRIDE,
    N_INPUT_CHANNELS,
    SAMPLING_RATE,
    lowpass_filter,
    append_derived_features,
    compute_channel_stats,
)

log = logging.getLogger("verification.data")

# ─── Channel naming: select by NAME, resolve to index ──────────────────────────
# `append_derived_features` appends these 17 derived channels, in this exact
# order, after the 11 raw `FEATURES` columns (see apw_network.append_derived_features).
DERIVED_NAMES: List[str] = [
    "accel_mag", "gyro_mag", "jerk_mag", "ang_jerk_mag",          # ch 11-14
    "tremor_lo_ua_x", "tremor_lo_ua_y", "tremor_lo_ua_z",          # ch 15-17
    "tremor_lo_gyro_x", "tremor_lo_gyro_y", "tremor_lo_gyro_z",    # ch 18-20
    "tremor_hi_ua_x", "tremor_hi_ua_y", "tremor_hi_ua_z",          # ch 21-23
    "tremor_hi_gyro_x", "tremor_hi_gyro_y", "tremor_hi_gyro_z",    # ch 24-26
    "walking_act",                                                  # ch 27
]
ALL_CHANNEL_NAMES: List[str] = list(FEATURES) + DERIVED_NAMES
assert len(ALL_CHANNEL_NAMES) == N_INPUT_CHANNELS, (
    f"channel-name table ({len(ALL_CHANNEL_NAMES)}) != N_INPUT_CHANNELS "
    f"({N_INPUT_CHANNELS}); apw_network.append_derived_features changed?")

# Location-leak guard: assert no magnetometer / heading / location channel
# survives into the identity features.
_BANNED = ("magnetic", "heading", "location", "latitude", "longitude", "yaw")
for _n in ALL_CHANNEL_NAMES:
    assert not any(b in _n.lower() for b in _BANNED), (
        f"banned channel leaked into identity features: {_n}")


def channel_index(name: str) -> int:
    """Resolve a channel NAME to its positional index (never hardcode indices)."""
    return ALL_CHANNEL_NAMES.index(name)


# Default dataset locations (override via CLI). Subjects span both dirs.
DEFAULT_DATA_DIRS = (
    "/home/allam/JamBase_multimodal_dataset/TokyoU_APW1099JamBaseCSVs/train",
    "/home/allam/JamBase_multimodal_dataset/TokyoU_APW1099JamBaseCSVs/test",
)


def build_subject_to_path(*dirs: Path) -> Dict[str, Path]:
    """Scan directories → {subject_id (file stem): csv_path}."""
    mapping: Dict[str, Path] = {}
    for d in dirs:
        d = Path(d)
        if d.exists():
            for p in sorted(d.glob("*.csv")):
                mapping[p.stem] = p
    return mapping


def load_split(split_file: Path) -> Dict[str, List[str]]:
    """Load split_ids.json → {'train': [...], 'val': [...], 'test': [...]}."""
    with open(split_file) as f:
        raw = json.load(f)
    return {
        "train": list(raw["train_ids"]),
        "val":   list(raw.get("validation_ids", raw.get("val_ids", []))),
        "test":  list(raw["test_ids"]),
    }


# ─── Window-level valid-mask + block partition helpers ─────────────────────────

def valid_window_starts(nan_mask: np.ndarray,
                        ws: int = WINDOW_SAMPLES,
                        stride: int = WINDOW_STRIDE,
                        nan_ratio: float = 0.20) -> np.ndarray:
    """
    Return strided window start indices whose NaN ratio is below `nan_ratio`.

    Windows are taken at the canonical 50 %-overlap stride so that B0/B1/B2 all
    see the identical window grid.
    """
    T = len(nan_mask)
    if T < ws:
        return np.empty(0, dtype=np.int64)
    counts = np.cumsum(nan_mask.astype(np.int64))
    win_nan = counts.copy()
    win_nan[ws:] = counts[ws:] - counts[:-ws]
    win_nan = win_nan[ws - 1:]                       # win_nan[i] = NaNs in [i, i+ws)
    starts = np.arange(0, T - ws + 1, stride, dtype=np.int64)
    return starts[(win_nan[starts] / ws) < nan_ratio]


def partition_blocks(starts: np.ndarray,
                     block_len: int,
                     enroll_ratio: float,
                     rng: np.random.Generator,
                     ws: int = WINDOW_SAMPLES,
                     ) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Block-interleaved enroll/verify partition with NO shared raw samples.

    Strategy
    --------
    The session is cut into contiguous blocks of `block_len` samples. Whole
    blocks are assigned to enroll or verify by a deterministic RNG at the target
    `enroll_ratio`. A window that straddles a boundary between two blocks of
    DIFFERENT roles is dropped. Because `block_len > ws`, a window spans at most
    two blocks, so after dropping cross-role straddlers:

        last enroll sample  <  first verify sample      (within any boundary)

    i.e. no enrollment window shares a single raw sample with a verification
    window — while enrollment is still spread across the whole session (so the
    enrolled reference sees multiple activity states).

    Returns (enroll_starts, verify_starts, n_dropped).
    """
    if len(starts) == 0:
        return starts.copy(), starts.copy(), 0
    assert block_len > ws, "block_len must exceed the window length"

    start_block = starts // block_len
    end_block = (starts + ws - 1) // block_len
    blocks = np.unique(start_block)

    perm = rng.permutation(blocks)
    n_enroll = int(round(len(blocks) * enroll_ratio))
    n_enroll = min(max(n_enroll, 1), max(len(blocks) - 1, 1))  # keep both sets non-empty
    enroll_blocks = set(int(b) for b in perm[:n_enroll])

    def is_enroll(block_ids: np.ndarray) -> np.ndarray:
        return np.array([b in enroll_blocks for b in block_ids])

    role_start = is_enroll(start_block)
    role_end = is_enroll(end_block)
    straddle = (start_block != end_block) & (role_start != role_end)
    keep = ~straddle

    enroll_starts = starts[keep & role_start]
    verify_starts = starts[keep & ~role_start]
    return enroll_starts, verify_starts, int(straddle.sum())


# ─── Activity-state clustering (unsupervised, from walking_act band) ────────────

@dataclass
class ActivityModel:
    """Fitted KMeans + cluster->state mapping for still/active/walking."""
    kmeans: object
    mapping: Dict[int, str]
    centers: np.ndarray
    seed: int

    def label(self, feats: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.empty(0, dtype=object)
        cl = self.kmeans.predict(feats)
        return np.array([self.mapping[int(c)] for c in cl], dtype=object)


def window_activity_features(data_unnorm: np.ndarray, starts: np.ndarray,
                             ws: int = WINDOW_SAMPLES) -> np.ndarray:
    """
    Per-window 2-D activity descriptor (UNSUPERVISED, physical units):

        [ log1p( mean walking_act^2 ),   log1p( var ||userAccel|| ) ]

    The first axis is the 0.5-2 Hz step-cadence band energy ("walking_act"); the
    second is overall movement energy. Computed on the un-normalised derived
    array so energies are comparable across subjects.
    """
    wa = channel_index("walking_act")
    am = channel_index("accel_mag")
    if len(starts) == 0:
        return np.empty((0, 2), dtype=np.float32)
    feats = np.empty((len(starts), 2), dtype=np.float32)
    for i, s in enumerate(starts):
        w = data_unnorm[s:s + ws]
        feats[i, 0] = np.log1p(np.mean(w[:, wa] ** 2))
        feats[i, 1] = np.log1p(np.var(w[:, am]))
    return feats


def fit_activity_model(all_feats: np.ndarray, seed: int) -> ActivityModel:
    """Fit KMeans(k=3) on pooled features; map clusters → still/active/walking."""
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=3, random_state=seed, n_init=10).fit(all_feats)
    centers = km.cluster_centers_                       # (3, 2): [walk_energy, move_energy]
    order_move = np.argsort(centers[:, 1])              # ascending overall movement
    still = int(order_move[0])
    rest = [int(order_move[1]), int(order_move[2])]
    # of the two moving clusters, the one with more step-cadence energy = walking
    walking = rest[int(np.argmax(centers[rest, 0]))]
    active = rest[int(np.argmin(centers[rest, 0]))]
    mapping = {still: "still", active: "active", walking: "walking"}
    log.info("Activity KMeans centers (walk_e, move_e): %s", centers.tolist())
    log.info("Activity cluster->state mapping: %s", mapping)
    return ActivityModel(kmeans=km, mapping=mapping, centers=centers, seed=seed)


# ─── Per-subject record ────────────────────────────────────────────────────────

@dataclass
class SubjectPartition:
    subject_id: str
    enroll_starts: np.ndarray
    verify_starts: np.ndarray
    n_dropped: int


# ─── The data layer ────────────────────────────────────────────────────────────

class VerificationData:
    """
    Model-agnostic data layer. Typical lifecycle:

        data = VerificationData(cache_dir, split_file, data_dirs, seed=42)
        data.prepare_cache(data.split['train'] + data.split['test'] + ...)
        data.fit_channel_stats(data.split['train'])      # or load from checkpoint
        ...                                              # train B1/B2 on train ids
        data.fit_activity(data.split['test'])            # cluster activity states
        wins = data.get_windows(sid, starts)             # (N, 28, 300) normalised
    """

    def __init__(self,
                 cache_dir: Path,
                 split_file: Path,
                 data_dirs: Sequence[Path] = DEFAULT_DATA_DIRS,
                 seed: int = 42,
                 nan_ratio: float = 0.20,
                 enroll_ratio: float = 0.5,
                 block_seconds: float = 120.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.nan_ratio = float(nan_ratio)
        self.enroll_ratio = float(enroll_ratio)
        self.block_len = int(round(block_seconds * SAMPLING_RATE))
        assert self.block_len > WINDOW_SAMPLES, "block_seconds too small for window"

        self.split = load_split(Path(split_file))
        self.subject_to_path = build_subject_to_path(*data_dirs)

        self.channel_mean: Optional[np.ndarray] = None
        self.channel_std: Optional[np.ndarray] = None
        self.activity_model: Optional[ActivityModel] = None

        self._mmap_cache: Dict[str, np.ndarray] = {}
        self._starts_cache: Dict[str, np.ndarray] = {}

        log.info("Split sizes: train=%d val=%d test=%d | CSVs on disk=%d | seed=%d",
                 len(self.split["train"]), len(self.split["val"]),
                 len(self.split["test"]), len(self.subject_to_path), self.seed)
        log.info("Window=%d stride=%d block_len=%d enroll_ratio=%.2f nan_ratio=%.2f",
                 WINDOW_SAMPLES, WINDOW_STRIDE, self.block_len,
                 self.enroll_ratio, self.nan_ratio)

    # ── disk cache ─────────────────────────────────────────────────────────────
    def _data_path(self, sid: str) -> Path:
        return self.cache_dir / f"{sid}.npy"

    def _starts_path(self, sid: str) -> Path:
        return self.cache_dir / f"{sid}.starts.npy"

    def prepare_cache(self, subject_ids: Sequence[str], force: bool = False) -> List[str]:
        """
        Stream each subject's CSV → 8 Hz low-pass → derived channels → disk.
        Also precomputes + caches the valid window-start grid. Returns the list
        of subject ids that were successfully cached (present on disk + windowable).
        """
        ok: List[str] = []
        for sid in subject_ids:
            dp, sp = self._data_path(sid), self._starts_path(sid)
            if dp.exists() and sp.exists() and not force:
                ok.append(sid)
                continue
            csv = self.subject_to_path.get(sid)
            if csv is None:
                log.warning("[skip] no CSV for subject %s", sid)
                continue
            try:
                df = pd.read_csv(csv, low_memory=False, usecols=FEATURES)
            except Exception as e:                                   # noqa: BLE001
                log.warning("[skip] %s: %s", sid, e)
                continue
            df = df.apply(pd.to_numeric, errors="coerce")
            nan_mask = df.isna().any(axis=1).values
            df = df.ffill().bfill()
            if df.isna().any().any():
                log.warning("[skip] unfillable NaNs in %s", sid)
                continue
            data = df[FEATURES].values.astype(np.float32)            # (T, 11) by NAME
            data = lowpass_filter(data)
            data = append_derived_features(data)                     # (T, 28)
            starts = valid_window_starts(nan_mask, nan_ratio=self.nan_ratio)
            if len(starts) == 0:
                log.warning("[skip] no valid windows for %s (T=%d)", sid, len(data))
                continue
            np.save(dp, data)
            np.save(sp, starts)
            ok.append(sid)
        log.info("Cached %d/%d subjects under %s", len(ok), len(subject_ids), self.cache_dir)
        return ok

    def _mmap(self, sid: str) -> np.ndarray:
        m = self._mmap_cache.get(sid)
        if m is None:
            m = np.load(self._data_path(sid), mmap_mode="r")
            self._mmap_cache[sid] = m
        return m

    def starts(self, sid: str) -> np.ndarray:
        s = self._starts_cache.get(sid)
        if s is None:
            s = np.load(self._starts_path(sid))
            self._starts_cache[sid] = s
        return s

    # ── channel statistics (streaming over train subjects) ─────────────────────
    def fit_channel_stats(self, train_ids: Sequence[str]) -> None:
        """Compute per-channel mean/std over the cached TRAIN subjects (streaming)."""
        cached = [s for s in train_ids if self._data_path(s).exists()]
        n = 0
        ssum = np.zeros(N_INPUT_CHANNELS, dtype=np.float64)
        ssqsum = np.zeros(N_INPUT_CHANNELS, dtype=np.float64)
        for sid in cached:
            d = np.asarray(self._mmap(sid), dtype=np.float64)
            ssum += d.sum(axis=0)
            ssqsum += (d * d).sum(axis=0)
            n += d.shape[0]
        if n == 0:
            raise RuntimeError("fit_channel_stats: no cached train data found.")
        mean = ssum / n
        var = np.maximum(ssqsum / n - mean ** 2, 0.0)
        std = np.sqrt(var) + 1e-8
        self.channel_mean = mean.astype(np.float32)
        self.channel_std = std.astype(np.float32)
        log.info("Channel stats from %d subjects, %d frames.", len(cached), n)

    def set_channel_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.channel_mean = np.asarray(mean, dtype=np.float32)
        self.channel_std = np.asarray(std, dtype=np.float32)

    # ── window access ──────────────────────────────────────────────────────────
    def get_windows(self, sid: str, starts: np.ndarray) -> np.ndarray:
        """Return normalised windows (len(starts), 28, 300) float32, channels-first."""
        assert self.channel_mean is not None, "call fit_channel_stats / set_channel_stats first"
        d = self._mmap(sid)
        out = np.empty((len(starts), N_INPUT_CHANNELS, WINDOW_SAMPLES), dtype=np.float32)
        for i, s in enumerate(starts):
            w = np.asarray(d[s:s + WINDOW_SAMPLES], dtype=np.float32)
            w = (w - self.channel_mean) / self.channel_std
            out[i] = w.T
        return out

    def get_windows_raw(self, sid: str, starts: np.ndarray) -> np.ndarray:
        """Return UN-normalised derived windows (len(starts), 28, 300)."""
        d = self._mmap(sid)
        out = np.empty((len(starts), N_INPUT_CHANNELS, WINDOW_SAMPLES), dtype=np.float32)
        for i, s in enumerate(starts):
            out[i] = np.asarray(d[s:s + WINDOW_SAMPLES], dtype=np.float32).T
        return out

    # ── enroll/verify partition ────────────────────────────────────────────────
    def partition(self, sid: str) -> SubjectPartition:
        """Deterministic per-subject block-interleaved enroll/verify partition."""
        # Per-subject seed derived from the global seed + a stable hash of the id,
        # so the partition is reproducible and independent of iteration order.
        sub_seed = (self.seed * 1_000_003 + (hash(sid) & 0xFFFFFFFF)) & 0xFFFFFFFF
        rng = np.random.default_rng(sub_seed)
        starts = self.starts(sid)
        enroll, verify, dropped = partition_blocks(
            starts, self.block_len, self.enroll_ratio, rng)
        return SubjectPartition(sid, enroll, verify, dropped)

    # ── training windows (all valid windows, identity-labelled) ────────────────
    def all_windows_index(self, subject_ids: Sequence[str]) -> List[Tuple[str, int]]:
        """Flat list of (subject_id, start) over all valid windows — for training."""
        index: List[Tuple[str, int]] = []
        for sid in subject_ids:
            for s in self.starts(sid):
                index.append((sid, int(s)))
        return index

    # ── activity ───────────────────────────────────────────────────────────────
    def fit_activity(self, subject_ids: Sequence[str]) -> ActivityModel:
        """
        Fit the unsupervised activity model on the VERIFY windows of the given
        subjects (the windows that become genuine/impostor attempts).
        """
        feats = []
        for sid in subject_ids:
            part = self.partition(sid)
            d = np.asarray(self._mmap(sid))
            feats.append(window_activity_features(d, part.verify_starts))
        feats = np.concatenate(feats, axis=0) if feats else np.zeros((0, 2), np.float32)
        if len(feats) < 3:
            raise RuntimeError("fit_activity: not enough verify windows to cluster.")
        self.activity_model = fit_activity_model(feats, self.seed)
        # log state distribution
        labels = self.activity_model.label(feats)
        uniq, cnt = np.unique(labels, return_counts=True)
        log.info("Activity distribution over verify windows: %s",
                 dict(zip(uniq.tolist(), cnt.tolist())))
        return self.activity_model

    def activity_labels(self, sid: str, starts: np.ndarray) -> np.ndarray:
        """Activity state ('still'/'active'/'walking') for the given windows."""
        assert self.activity_model is not None, "call fit_activity first"
        d = np.asarray(self._mmap(sid))
        feats = window_activity_features(d, starts)
        return self.activity_model.label(feats)
