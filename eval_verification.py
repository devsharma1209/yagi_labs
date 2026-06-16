"""
eval_verification.py
====================
Shared evaluation CLI for all three baselines (B0 / B1 / B2). It builds the
embeddings for the requested model and runs the ONE verification harness in
verification_eval.py, printing EER, FAR/FRR@EER, per-activity-state EER and
rank-1, with the within-session caveat in the header.

  B0 (classical) — no checkpoint; runs cosine-to-enrolled-mean AND one-class SVM.
  B1 / B2        — load a checkpoint from train_verification.py; cosine scorer.

Examples
--------
  python eval_verification.py --model b0 --split test \
      --data_dirs /path/train /path/test --cache_dir ./cache_verification

  python eval_verification.py --model b1 --split test \
      --checkpoint ./checkpoints_verification/b1.pt \
      --data_dirs /path/train /path/test --cache_dir ./cache_verification
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from verification_data import VerificationData, DEFAULT_DATA_DIRS
from verification_embed import (
    compute_deep_embeddings, compute_b0_embeddings, fit_b0_scaler,
)
from verification_eval import (
    CosineScorer, OCSVMScorer, run_verification, format_report, result_to_dict,
)


def main(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    log = logging.getLogger("verification.eval.cli")

    data = VerificationData(
        cache_dir=Path(args.cache_dir),
        split_file=Path(args.split_file),
        data_dirs=[Path(d) for d in args.data_dirs],
        seed=args.seed,
        enroll_ratio=args.enroll_ratio,
        block_seconds=args.block_seconds,
    )

    eval_ids = data.prepare_cache(data.split[args.split])
    if len(eval_ids) < 2:
        raise RuntimeError(f"Need >=2 cached {args.split} subjects; got {len(eval_ids)}.")
    log.info("Evaluating %d %s subjects.", len(eval_ids), args.split)

    config = {
        "model": args.model, "split": args.split, "seed": args.seed,
        "n_subjects": len(eval_ids), "enroll_ratio": args.enroll_ratio,
        "block_seconds": args.block_seconds,
        "impostors_per_user": args.impostors_per_user,
        "rank1_max_attempts": args.rank1_max_attempts,
    }

    results = []
    if args.model == "b0":
        # channel stats + feature scaler from TRAIN identities (never the eval set).
        train_ids = data.prepare_cache(data.split["train"])
        data.fit_channel_stats(train_ids)
        data.fit_activity(eval_ids)
        scaler = fit_b0_scaler(data, train_ids, seed=args.seed)
        emb = compute_b0_embeddings(data, eval_ids, scaler)
        for scorer in (CosineScorer(), OCSVMScorer(nu=args.ocsvm_nu)):
            log.info("Running scorer: %s", scorer.name)
            results.append(run_verification(
                emb, scorer, seed=args.seed,
                impostors_per_user=args.impostors_per_user,
                rank1_max_attempts=args.rank1_max_attempts))
    else:
        import torch
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for B1/B2.")
        device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu")
                              else "cpu")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        from verification_models import build_model
        model = build_model(ckpt.get("model", args.model),
                            hidden_size=ckpt.get("hidden_size", args.hidden_size),
                            embed_dim=ckpt.get("embed_dim", 128)).to(device)
        model.load_state_dict(ckpt["network"])
        data.set_channel_stats(ckpt["channel_mean"], ckpt["channel_std"])
        data.fit_activity(eval_ids)
        emb = compute_deep_embeddings(model, data, eval_ids, device, args.batch_size)
        config["checkpoint"] = args.checkpoint
        log.info("Running scorer: cosine")
        results.append(run_verification(
            emb, CosineScorer(), seed=args.seed,
            impostors_per_user=args.impostors_per_user,
            rank1_max_attempts=args.rank1_max_attempts))
        if args.ocsvm:
            log.info("Running scorer: ocsvm")
            results.append(run_verification(
                emb, OCSVMScorer(nu=args.ocsvm_nu), seed=args.seed,
                impostors_per_user=args.impostors_per_user,
                rank1_max_attempts=args.rank1_max_attempts))

    report = format_report(args.model, results, config)
    print("\n" + report)

    if args.out_json:
        out = {"config": config, "results": [result_to_dict(r) for r in results]}
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2, default=str)
        log.info("Wrote results → %s", args.out_json)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate B0/B1/B2 verification baselines")
    p.add_argument("--model", choices=["b0", "b1", "b2"], required=True)
    p.add_argument("--checkpoint", default=None, help="required for b1/b2")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--data_dirs", nargs="+", default=list(DEFAULT_DATA_DIRS))
    p.add_argument("--split_file", default="split_ids.json")
    p.add_argument("--cache_dir", default="./cache_verification")
    p.add_argument("--out_json", default=None)
    p.add_argument("--enroll_ratio", type=float, default=0.5)
    p.add_argument("--block_seconds", type=float, default=120.0)
    p.add_argument("--impostors_per_user", type=int, default=2000)
    p.add_argument("--rank1_max_attempts", type=int, default=4000)
    p.add_argument("--ocsvm", action="store_true", help="also run OC-SVM for b1/b2")
    p.add_argument("--ocsvm_nu", type=float, default=0.1)
    p.add_argument("--hidden_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
