from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from minimal_act.config import load_app_config, parse_device, read_dataset_info, read_normalization_stats
from minimal_act.dataset import DATA_ALIGNMENT, LeRobotACTDataset
from minimal_act.model import LeRobotACTConfig, LeRobotACTPolicy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a LeRobot-style ACT on the existing LeRobot dataset.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", default="outputs/train/minimal_act")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--n-action-steps", type=int, default=1)
    parser.add_argument("--dim-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--dim-feedforward", type=int, default=3200)
    parser.add_argument("--n-encoder-layers", type=int, default=4)
    parser.add_argument("--n-decoder-layers", type=int, default=1)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--n-vae-encoder-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--pretrained-backbone", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def main() -> None:
    args = parse_args()
    app_cfg = load_app_config(args.config)
    dataset_info = read_dataset_info(app_cfg.dataset.root)
    stats = read_normalization_stats(app_cfg.dataset.root)
    device = parse_device(args.device)
    set_seed(args.seed)

    dataset = LeRobotACTDataset(
        dataset_cfg=app_cfg.dataset,
        dataset_info=dataset_info,
        stats=stats,
        chunk_size=args.chunk_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    batch_iter = cycle(loader)

    policy_cfg = LeRobotACTConfig(
        state_dim=dataset_info.state_dim,
        action_dim=dataset_info.action_dim,
        chunk_size=args.chunk_size,
        image_height=dataset_info.image_height,
        image_width=dataset_info.image_width,
        n_action_steps=args.n_action_steps,
        dim_model=args.dim_model,
        n_heads=args.n_heads,
        dim_feedforward=args.dim_feedforward,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        latent_dim=args.latent_dim,
        n_vae_encoder_layers=args.n_vae_encoder_layers,
        dropout=args.dropout,
        kl_weight=args.kl_weight,
        pretrained_backbone=args.pretrained_backbone,
    )
    policy = LeRobotACTPolicy(policy_cfg).to(device)

    backbone_params = []
    other_params = []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("model.backbone"):
            backbone_params.append(param)
        else:
            other_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": backbone_params, "lr": args.lr_backbone},
        ],
        weight_decay=args.weight_decay,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []

    policy.train()
    for step in range(1, args.steps + 1):
        raw_batch = next(batch_iter)
        batch = {
            "observation.state": raw_batch["observation.state"].to(device),
            "observation.images": [raw_batch["image"].to(device)],
            "action": raw_batch["action"].to(device),
            "action_is_pad": raw_batch["action_is_pad"].to(device),
        }
        loss, loss_dict = policy(batch)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            record = {"step": float(step), "loss": float(loss.item()), **loss_dict}
            history.append(record)
            print(
                f"step={step} "
                f"loss={record['loss']:.6f} "
                f"l1={record['l1_loss']:.6f} "
                + (f"kld={record['kld_loss']:.6f}" if "kld_loss" in record else "")
            )

    checkpoint = {
        "model_state": policy.state_dict(),
        "model_config": policy_cfg.to_dict(),
        "normalization": {
            "state_mean": stats.state_mean,
            "state_std": stats.state_std,
            "action_mean": stats.action_mean,
            "action_std": stats.action_std,
        },
        "dataset": {
            "repo_id": app_cfg.dataset.repo_id,
            "root": str(app_cfg.dataset.root),
            "image_key": dataset_info.image_key,
            "image_height": dataset_info.image_height,
            "image_width": dataset_info.image_width,
            "task": app_cfg.dataset.task,
            "robot_type": app_cfg.dataset.robot_type,
            "base_height": app_cfg.dataset.base_height,
            "data_alignment": DATA_ALIGNMENT,
        },
        "train_args": vars(args),
        "source_config": str(app_cfg.config_path),
    }
    checkpoint_path = output_dir / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    (output_dir / "train_log.json").write_text(json.dumps(history, indent=2))
    print(f"checkpoint={checkpoint_path}")


if __name__ == "__main__":
    main()
