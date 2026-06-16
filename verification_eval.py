"""
verification_eval.py
====================
The ONE shared evaluation harness used by all three baselines (B0/B1/B2).

Protocol (open-set, within-session)
-----------------------------------
For each held-out test subject:
  * enroll reference = aggregate of their ENROLLMENT-window embeddings,
  * genuine attempts  = their VERIFICATION-window embeddings,
  * impostor attempts = verification-window embeddings from OTHER test subjects.
Scores sweep a threshold tau and we report:
  * EER, with FAR and FRR at the EER threshold,
  * EER broken down by unsupervised activity state (still / active / walking),
  * Rank-1 identification accuracy.

A pluggable `Scorer` lets the same harness run cosine-to-enrolled-mean (B0/B1/B2)
and a per-user one-class SVM (B0) without changing the protocol.

Evaluation caveat (printed in every report header)
--------------------------------------------------
Subjects were recorded in a SINGLE session, so this evaluation does NOT capture
cross-session variability (watch re-placement, day-to-day behavioural drift).
Reported EER is a WITHIN-SESSION LOWER BOUND; cross-session robustness is left
for future work.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger("verification.eval")

ACTIVITY_STATES = ("still", "active", "walking")

CAVEAT = (
    "Subjects were recorded in a single session, so our evaluation does not\n"
    "  capture cross-session variability (watch re-placement, day-to-day\n"
    "  behavioral drift). Reported EER should be read as a WITHIN-SESSION LOWER\n"
    "  BOUND; cross-session robustness is left for future work."
)


# ─── EER ───────────────────────────────────────────────────────────────────────

def compute_eer(genuine: np.ndarray, impostor: np.ndarray):
    """
    Equal Error Rate from genuine/impostor score arrays (higher score = more
    likely genuine; an attempt is ACCEPTED iff score >= tau).

    Returns (eer, threshold, far_at_eer, frr_at_eer). NaN if a side is empty.
    """
    genuine = np.asarray(genuine, dtype=np.float64)
    impostor = np.asarray(impostor, dtype=np.float64)
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    g = np.sort(genuine)
    im = np.sort(impostor)
    ts = np.unique(np.concatenate([
        genuine, impostor,
        [min(g[0], im[0]) - 1.0, max(g[-1], im[-1]) + 1.0]]))
    # FRR(t) = P(genuine rejected)  = P(genuine < t)
    frr = np.searchsorted(g, ts, side="left") / len(g)
    # FAR(t) = P(impostor accepted) = P(impostor >= t)
    far = (len(im) - np.searchsorted(im, ts, side="left")) / len(im)
    idx = int(np.argmin(np.abs(far - frr)))
    eer = float((far[idx] + frr[idx]) / 2.0)
    return eer, float(ts[idx]), float(far[idx]), float(frr[idx])


# ─── Scorers ───────────────────────────────────────────────────────────────────

class Scorer:
    name = "base"

    def fit(self, enroll: np.ndarray):
        raise NotImplementedError

    def score(self, model, attempts: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class CosineScorer(Scorer):
    """Reference = L2-normalised mean enroll embedding; score = cosine similarity."""
    name = "cosine"

    @staticmethod
    def _norm(v: np.ndarray) -> np.ndarray:
        return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

    def fit(self, enroll: np.ndarray) -> np.ndarray:
        return self._norm(enroll.mean(axis=0))

    def score(self, model: np.ndarray, attempts: np.ndarray) -> np.ndarray:
        return self._norm(attempts) @ model


class OCSVMScorer(Scorer):
    """Per-user one-class SVM (RBF); score = signed decision function."""
    name = "ocsvm"

    def __init__(self, nu: float = 0.1, gamma: str = "scale"):
        self.nu = nu
        self.gamma = gamma

    def fit(self, enroll: np.ndarray):
        from sklearn.svm import OneClassSVM
        return OneClassSVM(nu=self.nu, gamma=self.gamma).fit(enroll)

    def score(self, model, attempts: np.ndarray) -> np.ndarray:
        return model.decision_function(attempts)


# ─── Embedding container ───────────────────────────────────────────────────────
# emb_by_subject[sid] = {'enroll': (Ne,D), 'verify': (Nv,D), 'verify_activity': (Nv,)}


@dataclass
class VerificationResult:
    scorer: str
    n_subjects: int
    n_genuine: int
    n_impostor: int
    eer: float
    threshold: float
    far_at_eer: float
    frr_at_eer: float
    per_activity: Dict[str, dict]
    rank1: float
    rank1_n: int
    seed: int
    extra: dict = field(default_factory=dict)


def run_verification(emb_by_subject: Dict[str, dict],
                     scorer: Scorer,
                     seed: int = 42,
                     impostors_per_user: int = 2000,
                     rank1_max_attempts: int = 4000) -> VerificationResult:
    """Run the full verification protocol for one scorer over the given embeddings."""
    rng = np.random.default_rng(seed)
    sids = sorted(emb_by_subject)
    models = {sid: scorer.fit(emb_by_subject[sid]["enroll"]) for sid in sids}

    # Global verify pool (for impostor sampling), tagged with owner + activity.
    verify_emb = {sid: emb_by_subject[sid]["verify"] for sid in sids}
    verify_act = {sid: np.asarray(emb_by_subject[sid]["verify_activity"]) for sid in sids}
    all_emb = np.concatenate([verify_emb[s] for s in sids], axis=0)
    all_owner = np.concatenate([[s] * len(verify_emb[s]) for s in sids]).astype(object)
    all_act = np.concatenate([verify_act[s] for s in sids]).astype(object)

    scores: List[float] = []
    is_gen: List[int] = []
    acts: List[str] = []

    for sid in sids:
        m = models[sid]
        # genuine
        g = scorer.score(m, verify_emb[sid])
        scores.extend(g.tolist())
        is_gen.extend([1] * len(g))
        acts.extend(verify_act[sid].tolist())
        # impostors: sample from other subjects' verify windows
        cand = np.where(all_owner != sid)[0]
        if len(cand) == 0:
            continue
        k = min(impostors_per_user, len(cand))
        sel = rng.choice(cand, size=k, replace=False)
        isc = scorer.score(m, all_emb[sel])
        scores.extend(isc.tolist())
        is_gen.extend([0] * len(isc))
        acts.extend(all_act[sel].tolist())

    scores = np.asarray(scores)
    is_gen = np.asarray(is_gen)
    acts = np.asarray(acts, dtype=object)

    gmask = is_gen == 1
    eer, thr, far, frr = compute_eer(scores[gmask], scores[~gmask])

    # per-activity EER (genuine vs impostor attempts of the SAME activity state)
    per_activity: Dict[str, dict] = {}
    for st in ACTIVITY_STATES:
        sm = acts == st
        ge = scores[sm & gmask]
        im = scores[sm & ~gmask]
        e, t, fa, fr = compute_eer(ge, im)
        per_activity[st] = {
            "eer": e, "threshold": t, "far_at_eer": fa, "frr_at_eer": fr,
            "n_genuine": int(len(ge)), "n_impostor": int(len(im)),
        }

    rank1, rank1_n = _rank1(emb_by_subject, models, scorer, sids, rng, rank1_max_attempts)

    res = VerificationResult(
        scorer=scorer.name,
        n_subjects=len(sids),
        n_genuine=int(gmask.sum()),
        n_impostor=int((~gmask).sum()),
        eer=eer, threshold=thr, far_at_eer=far, frr_at_eer=frr,
        per_activity=per_activity,
        rank1=rank1, rank1_n=rank1_n, seed=seed,
    )
    return res


def _rank1(emb_by_subject, models, scorer, sids, rng, max_attempts) -> tuple:
    """
    Rank-1 (closed-set over the test gallery): for each genuine attempt, does the
    TRUE owner's enrolled reference score highest among all enrolled references?
    """
    # gather genuine attempts (subsample for tractability with OC-SVM)
    attempts, owners = [], []
    for sid in sids:
        v = emb_by_subject[sid]["verify"]
        attempts.append(v)
        owners.extend([sid] * len(v))
    attempts = np.concatenate(attempts, axis=0)
    owners = np.asarray(owners, dtype=object)
    if len(attempts) == 0:
        return float("nan"), 0
    if len(attempts) > max_attempts:
        sel = rng.choice(len(attempts), size=max_attempts, replace=False)
        attempts, owners = attempts[sel], owners[sel]

    # score matrix (n_attempts, n_users)
    S = np.empty((len(attempts), len(sids)), dtype=np.float64)
    for j, sid in enumerate(sids):
        S[:, j] = scorer.score(models[sid], attempts)
    pred = np.array(sids, dtype=object)[np.argmax(S, axis=1)]
    correct = (pred == owners).mean()
    return float(correct), int(len(attempts))


# ─── Report ────────────────────────────────────────────────────────────────────

def format_report(model_name: str, results: Sequence[VerificationResult],
                  config: dict) -> str:
    lines: List[str] = []
    bar = "=" * 72
    lines.append(bar)
    lines.append(f"OPEN-SET USER VERIFICATION — model: {model_name.upper()}")
    lines.append(bar)
    lines.append("EVALUATION CAVEAT:")
    lines.append("  " + CAVEAT)
    lines.append(bar)
    lines.append("Configuration:")
    for k in sorted(config):
        lines.append(f"  {k:24s}: {config[k]}")
    lines.append(bar)

    for r in results:
        lines.append(f"\n[ scorer = {r.scorer} ]")
        lines.append(f"  Test subjects (gallery)   : {r.n_subjects}")
        lines.append(f"  Genuine / impostor attempts: {r.n_genuine:,} / {r.n_impostor:,}")
        lines.append(f"  EER                        : {r.eer*100:6.2f} %"
                     if r.eer == r.eer else "  EER                        :    n/a")
        if r.eer == r.eer:
            lines.append(f"  FAR @ EER threshold        : {r.far_at_eer*100:6.2f} %")
            lines.append(f"  FRR @ EER threshold        : {r.frr_at_eer*100:6.2f} %")
            lines.append(f"  EER threshold (tau)        : {r.threshold:.4f}")
        lines.append(f"  Rank-1 identification acc. : {r.rank1*100:6.2f} %  "
                     f"(n={r.rank1_n:,})" if r.rank1 == r.rank1
                     else "  Rank-1 identification acc. :    n/a")
        lines.append("  EER by activity state (unsupervised, from 0.5-2 Hz band):")
        for st in ACTIVITY_STATES:
            pa = r.per_activity.get(st, {})
            e = pa.get("eer", float("nan"))
            ng, ni = pa.get("n_genuine", 0), pa.get("n_impostor", 0)
            estr = f"{e*100:6.2f} %" if e == e else "   n/a "
            lines.append(f"    {st:8s} EER {estr}   "
                         f"(genuine={ng:,}, impostor={ni:,})")
    lines.append("\n" + bar)
    return "\n".join(lines)


def result_to_dict(r: VerificationResult) -> dict:
    d = r.__dict__.copy()
    return d
