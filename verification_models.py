"""
verification_models.py
=======================
Three open-set verification baselines, all in the SAME metric-learning framing:
a window -> embedding, where same-person windows are close and different-person
windows are far. Verification is "is this window within distance tau of the
enrolled owner's reference vector?" — there is deliberately NO softmax-over-N
classifier, so impostors never seen in training can be rejected.

  B0  classical floor (no deep learning)
      Per-window hand-crafted features (per-channel mean/std/skew/kurtosis/P10/P90
      /min/max + 4-band log-powers — the same statistics the existing
      _GlobalStatsEncoder / _BandPowerEncoder compute). The "embedding" is the
      standardised feature vector; scored by cosine-to-enrolled-mean AND a
      per-user one-class SVM (see eval_verification.py).

  B1  CNN embedding (main deep baseline)
      The existing dilated-residual CNN encoder from APW_Net with the age/gender
      heads stripped off and a single projection head to a 128-d L2-normalised
      embedding. Trained with supervised-contrastive (SupCon) loss.

  B2  GRU embedding (apples-to-apples)
      Same input, same 128-d L2-normalised output, same SupCon loss; a recurrent
      encoder instead of the CNN.

Identity (the CSV file stem) replaces age/gender as the supervision signal.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from apw_network import (
    APW_Net,
    N_INPUT_CHANNELS,
    WINDOW_SAMPLES,
    SAMPLING_RATE,
)

EMBED_DIM_DEFAULT = 128


# ─── B0: classical hand-crafted features ───────────────────────────────────────

# 4 physiological bands (mirror _BandPowerEncoder), applied to the first 6
# dynamic channels (userAccel XYZ + gyro XYZ).
_B0_BANDS = [(0.0, 1.0), (1.0, 3.0), (3.0, 7.0), (7.0, 10.0)]
_B0_N_DYN = 6


def classical_window_features(windows: np.ndarray,
                              fs: float = float(SAMPLING_RATE)) -> np.ndarray:
    """
    (N, C, T) normalised windows -> (N, C*8 + N_dyn*4) hand-crafted feature matrix.

    Per channel: mean, std, skew, excess-kurtosis, P10, P90, min, max  (8 stats).
    Plus log band-power in 4 bands for the 6 dynamic channels (24 features).
    For C=28: 28*8 + 24 = 248 features. Pure numpy — no deep learning.
    """
    x = windows.astype(np.float64)
    mu = x.mean(axis=-1)
    sd = x.std(axis=-1) + 1e-8
    z = (x - mu[..., None]) / sd[..., None]
    skew = (z ** 3).mean(axis=-1)
    kurt = (z ** 4).mean(axis=-1) - 3.0
    p10 = np.percentile(x, 10, axis=-1)
    p90 = np.percentile(x, 90, axis=-1)
    xmin = x.min(axis=-1)
    xmax = x.max(axis=-1)
    stats = np.concatenate([mu, sd, skew, kurt, p10, p90, xmin, xmax], axis=-1)

    T = windows.shape[-1]
    spec = np.abs(np.fft.rfft(x[:, :_B0_N_DYN, :], axis=-1)) ** 2     # (N, 6, F)
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    bp_parts = []
    for lo, hi in _B0_BANDS:
        m = (freqs >= lo) & (freqs < hi)
        bp_parts.append(np.log1p(spec[:, :, m].sum(axis=-1)))         # (N, 6)
    bp = np.concatenate(bp_parts, axis=-1)                            # (N, 24)

    return np.concatenate([stats, bp], axis=-1).astype(np.float32)


def b0_feature_dim(n_channels: int = N_INPUT_CHANNELS) -> int:
    return n_channels * 8 + _B0_N_DYN * len(_B0_BANDS)


# ─── B1: CNN embedding (reuse APW_Net encoder, strip heads) ─────────────────────

class CNNEmbedding(APW_Net):
    """
    APW_Net's dilated-residual + spectral + stats + band encoders, with the
    age/gender heads removed and a projection head to a 128-d L2-normalised
    embedding. Inherits APW_Net.__init__ so the encoder is byte-for-byte the same
    as the original model.
    """

    def __init__(self,
                 n_channels: int = N_INPUT_CHANNELS,
                 hidden_size: int = 256,
                 embed_dim: int = EMBED_DIM_DEFAULT,
                 n_groups: int = 8):
        super().__init__(n_channels=n_channels, hidden_size=hidden_size,
                         n_groups=n_groups)
        # Drop the task heads from the age/gender model — not used for metric learning.
        del self.age_head
        del self.gender_head
        self.embed_dim = embed_dim
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # type: ignore[override]
        feat_a = self.enc_A(x)
        feat_b = self.enc_B(feat_a)
        feat_c = self.enc_C(feat_b)
        p_fine = self.pool_fine(feat_a)
        p_mid = self.pool_mid(feat_b)
        p_coarse = self.pool_coarse(feat_c)
        spec_feat = self.spectral(x)
        stats_feat = self.stats_enc(x)
        band_feat = self.band_enc(x)
        combined = torch.cat(
            [p_fine, p_mid, p_coarse, spec_feat, stats_feat, band_feat], dim=-1)
        feat = self.fusion(combined)
        z = self.proj(feat)
        return F.normalize(z, dim=-1)


# ─── B2: GRU embedding (apples-to-apples) ──────────────────────────────────────

class GRUEmbedding(nn.Module):
    """
    Bidirectional GRU encoder with mean+last temporal pooling, projected to the
    same 128-d L2-normalised embedding as B1. Same input (B, 28, 300) and same
    SupCon loss, so the CNN-vs-RNN comparison is apples-to-apples.
    """

    def __init__(self,
                 n_channels: int = N_INPUT_CHANNELS,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 embed_dim: int = EMBED_DIM_DEFAULT):
        super().__init__()
        self.embed_dim = embed_dim
        self.gru = nn.GRU(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        feat_dim = hidden_size * 2 * 2   # (mean ‖ last), each bi-directional
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size * 2, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, C, T) -> (B, T, C)
        x = x.transpose(1, 2)
        out, _ = self.gru(x)                  # (B, T, 2H)
        pooled = torch.cat([out.mean(dim=1), out[:, -1, :]], dim=-1)
        z = self.proj(pooled)
        return F.normalize(z, dim=-1)


def build_model(name: str, hidden_size: int = 256,
                embed_dim: int = EMBED_DIM_DEFAULT) -> nn.Module:
    name = name.lower()
    if name == "b1":
        return CNNEmbedding(hidden_size=hidden_size, embed_dim=embed_dim)
    if name == "b2":
        return GRUEmbedding(hidden_size=max(128, hidden_size // 2), embed_dim=embed_dim)
    raise ValueError(f"build_model: '{name}' is not a deep model (use b1/b2).")


# ─── Supervised-contrastive loss ───────────────────────────────────────────────

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., 2020) over L2-normalised
    embeddings. More stable than triplet for this setting because every positive
    pair in the batch contributes, removing the need for online hard-triplet
    mining. Batches are identity-balanced (P subjects x K windows).

        L = -1/|P(i)| * sum_{p in P(i)} log( exp(z_i.z_p / t) /
                                             sum_{a != i} exp(z_i.z_a / t) )
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.t = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = embeddings.device
        B = embeddings.shape[0]
        sim = embeddings @ embeddings.t() / self.t              # (B, B)
        # numerical stability
        sim = sim - sim.max(dim=1, keepdim=True)[0].detach()

        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.t()).float().to(device)    # (B, B) same identity
        self_mask = torch.eye(B, device=device)
        pos_mask = pos_mask - self_mask                         # exclude self
        logits_mask = 1.0 - self_mask                           # exclude self from denom

        exp_sim = torch.exp(sim) * logits_mask
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = pos_mask.sum(dim=1)
        valid = pos_count > 0
        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1)[valid] / pos_count[valid]
        if mean_log_prob_pos.numel() == 0:
            return embeddings.sum() * 0.0                       # no positives in batch
        return -mean_log_prob_pos.mean()
