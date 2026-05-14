"""Train a CrowdNav diffusion planner with the DDPO-PP RL fine-tuning scheme.

Reproduces the multi-reward (collision + miss + jerk-rate) experiment reported in
Table I of "Non-differentiable Reward Optimization for Diffusion-based Autonomous
Motion Planning".

Example:
    python train.py \
        --config configs/crowdnav_train.yaml \
        --save runs/crowdnav \
        --exp_name multi_reward \
        --max_epochs 200 \
        --device 0
"""

import os
from argparse import ArgumentParser

import yaml
import torch
import pytorch_lightning as pl

from dataset.crowd_nav.datamodule_crowdnav import DataModule_CrowdNav
from methods.factory import method_factory
from models.forecaster import Default_Forecaster
from models.planner import Default_Planner


def main(args, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datamodule = DataModule_CrowdNav(args, cfg)

    forecaster = Default_Forecaster(args, cfg)
    planner = Default_Planner(args, cfg)
    forecaster.forecaster = forecaster.forecaster.to(device)
    planner.planner_encoder = planner.planner_encoder.to(device)
    planner.planner_diffusion = planner.planner_diffusion.to(device)

    if args.logger == "tensorboard":
        import datetime
        from torch.utils.tensorboard import SummaryWriter

        log_dir = os.path.join(
            args.save,
            f"{args.exp_name}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}",
        )
        viz_dir = os.path.join(log_dir, "viz")
        os.makedirs(viz_dir, exist_ok=True)
        logger = SummaryWriter(log_dir=log_dir)
        logger.viz_dir = viz_dir
    else:
        logger = None
        viz_dir = None

    Trainer = method_factory(args.method)(
        args, cfg, planner, forecaster, datamodule, logger, viz_dir
    )
    Trainer.fit()


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/crowdnav_train.yaml")
    parser.add_argument("--save", type=str, default="runs/crowdnav")
    parser.add_argument("--exp_name", type=str, default="multi_reward")
    parser.add_argument("--method", type=str, default="original_ddpo_trainer")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="optional DDPO snapshot to resume training from")
    parser.add_argument("--logger", type=str, default="tensorboard",
                        choices=["none", "tensorboard"])
    parser.add_argument("--max_epochs", type=int, default=200)
    parser.add_argument("--viz", action="store_true")
    parser.add_argument("--viz_interv", type=int, default=400)
    parser.add_argument("--device", type=str, default="0",
                        help="CUDA_VISIBLE_DEVICES value")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    if isinstance(cfg["trainer"]["lr"], str):
        cfg["trainer"]["lr"] = float(cfg["trainer"]["lr"])

    pl.seed_everything(cfg["seed"], workers=True)
    main(args, cfg)
