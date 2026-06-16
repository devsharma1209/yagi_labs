"""
train_verification.py
=====================
Train a metric-learning embedding network (B1 = CNN, B2 = GRU) for open-set
user verification, using SUBJECT IDENTITY as the supervision signal and
supervised-contrastive loss.

Only B1/B2 require training. B0 (classical) is training-free; evaluate it
directly with eval_verification.py.

Subject split is read from split_ids.json (train identities only are used here;
val/test identities are never seen). Everything stochastic is seeded and logged.

Example
-------
  python train_verification.py --model b1 \
      --data_dirs /path/train /path/test \
      --split_file split_ids.json \
      --cache_dir ./cache_verification \
      --epochs 50 --subjects_per_batch 16 --windows_per_subject 8 \
      --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from verification_data import VerificationData, DEFAULT_DATA_DIRS
from verification_models import build_model, SupConLoss, EMBED_DIM_DEFAULT
from verification_embed import compute_deep_embeddings
from verification_eval import CosineScorer, run_verification


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ─── Identity-labelled window dataset + balanced sampler ───────────────────────

class WindowDataset(Dataset):
    """Each item: (window (28,300) float32 tensor, identity label int)."""

    def __init__(self, data: VerificationData, subject_ids: List[str]):
        self.data = data
        self.index: List[Tuple[str, int]] = data.all_windows_index(subject_ids)
        uniq = sorted(set(sid for sid, _ in self.index))
        self.label_of: Dict[str, int] = {s: i for i, s in enumerate(uniq)}
        self.n_classes = len(uniq)
        # label -> dataset indices (for the balanced sampler)
        self.by_label: Dict[int, List[int]] = {i: [] for i in range(self.n_classes)}
        for di, (sid, _) in enumerate(self.index):
            self.by_label[self.label_of[sid]].append(di)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, di: int):
        sid, start = self.index[di]
        w = self.data.get_windows(sid, np.array([start], dtype=np.int64))[0]  # (28,300)
        return torch.from_numpy(w), self.label_of[sid]


class IdentityBalancedBatchSampler(Sampler):
    """Each batch = P subjects x K windows (P*K samples) for SupCon."""

    def __init__(self, dataset: WindowDataset, subjects_per_batch: int,
                 windows_per_subject: int, num_batches: int, seed: int = 42):
        self.ds = dataset
        self.P = subjects_per_batch
        self.K = windows_per_subject
        self.num_batches = num_batches
        self.rng = np.random.default_rng(seed)
        self.labels = [l for l, idxs in dataset.by_label.items() if len(idxs) > 0]

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            chosen = self.rng.choice(self.labels,
                                     size=min(self.P, len(self.labels)),
                                     replace=False)
            batch: List[int] = []
            for lab in chosen:
                pool = self.ds.by_label[lab]
                repl = len(pool) < self.K
                sel = self.rng.choice(pool, size=self.K, replace=repl)
                batch.extend(int(x) for x in sel)
            yield batch


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return xs, ys


# ─── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    log = logging.getLogger("verification.train")
    set_seed(args.seed)
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu")
                          else "cpu")
    log.info("Device: %s | seed: %d | model: %s", device, args.seed, args.model)

    data = VerificationData(
        cache_dir=Path(args.cache_dir),
        split_file=Path(args.split_file),
        data_dirs=[Path(d) for d in args.data_dirs],
        seed=args.seed,
        enroll_ratio=args.enroll_ratio,
        block_seconds=args.block_seconds,
    )

    log.info("[1] Caching train subjects...")
    train_ids = data.prepare_cache(data.split["train"])
    if not train_ids:
        raise RuntimeError("No train subjects cached — check --data_dirs / --split_file.")
    data.fit_channel_stats(train_ids)

    log.info("[2] Building dataset (%d train identities)...", len(train_ids))
    ds = WindowDataset(data, train_ids)
    log.info("  %d identities, %d windows total.", ds.n_classes, len(ds))
    # Clear mmap caches so DataLoader workers reopen lazily per process.
    data._mmap_cache.clear()
    sampler = IdentityBalancedBatchSampler(
        ds, args.subjects_per_batch, args.windows_per_subject,
        num_batches=args.batches_per_epoch, seed=args.seed)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate,
                        num_workers=args.workers,
                        persistent_workers=(args.workers > 0))

    log.info("[3] Building model...")
    model = build_model(args.model, hidden_size=args.hidden_size,
                        embed_dim=args.embed_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("  Trainable parameters: %d", n_params)

    loss_fn = SupConLoss(temperature=args.temperature)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)

    ckpt_path = Path(args.out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_eer = float("inf")

    log.info("[4] Training for %d epochs (%d batches/epoch, batch=%d)...",
             args.epochs, args.batches_per_epoch,
             args.subjects_per_batch * args.windows_per_subject)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for bi, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            z = model(x)
            loss = loss_fn(z, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        scheduler.step()
        avg = total / max(1, len(loader))
        msg = f"  Epoch {epoch:03d}/{args.epochs} | SupCon {avg:.4f} | LR {optimizer.param_groups[0]['lr']:.2e}"

        # Optional validation EER on disjoint val identities.
        val_eer = float("nan")
        if args.eval_every > 0 and (epoch % args.eval_every == 0 or epoch == args.epochs):
            try:
                val_eer = _val_eer(data, model, device, args)
                msg += f" | val EER {val_eer*100:.2f}%"
            except Exception as e:                                   # noqa: BLE001
                log.warning("  val EER skipped: %s", e)

        is_best = val_eer == val_eer and val_eer < best_eer
        if is_best:
            best_eer = val_eer
            msg += "  ★ best"
        log.info(msg)

        ckpt = {
            "model": args.model,
            "network": model.state_dict(),
            "channel_mean": data.channel_mean,
            "channel_std": data.channel_std,
            "hidden_size": args.hidden_size,
            "embed_dim": args.embed_dim,
            "epoch": epoch,
            "val_eer": val_eer,
            "args": vars(args),
        }
        torch.save(ckpt, ckpt_path)
        if is_best:
            torch.save(ckpt, ckpt_path.with_suffix(".best.pt"))

    log.info("Training complete. Best val EER: %.2f%%  → %s",
             best_eer * 100 if best_eer < float("inf") else float("nan"), ckpt_path)


def _val_eer(data: VerificationData, model, device, args) -> float:
    val_ids = data.prepare_cache(data.split["val"])
    if len(val_ids) < 2:
        raise RuntimeError("not enough val subjects")
    data.fit_activity(val_ids)
    emb = compute_deep_embeddings(model, data, val_ids, device, args.batch_size)
    res = run_verification(emb, CosineScorer(), seed=args.seed,
                           impostors_per_user=args.impostors_per_user,
                           rank1_max_attempts=args.rank1_max_attempts)
    return res.eer


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train B1/B2 verification embedding")
    p.add_argument("--model", choices=["b1", "b2"], default="b1")
    p.add_argument("--data_dirs", nargs="+", default=list(DEFAULT_DATA_DIRS))
    p.add_argument("--split_file", default="split_ids.json")
    p.add_argument("--cache_dir", default="./cache_verification")
    p.add_argument("--out", default="./checkpoints_verification/b1.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--subjects_per_batch", type=int, default=16, help="P in P×K batch")
    p.add_argument("--windows_per_subject", type=int, default=8, help="K in P×K batch")
    p.add_argument("--batches_per_epoch", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--hidden_size", type=int, default=256)
    p.add_argument("--embed_dim", type=int, default=EMBED_DIM_DEFAULT)
    p.add_argument("--enroll_ratio", type=float, default=0.5)
    p.add_argument("--block_seconds", type=float, default=120.0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=256, help="inference batch for eval")
    p.add_argument("--eval_every", type=int, default=10, help="0 disables val EER")
    p.add_argument("--impostors_per_user", type=int, default=2000)
    p.add_argument("--rank1_max_attempts", type=int, default=4000)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
