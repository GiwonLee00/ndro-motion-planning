"""Evaluate a DDPO-fine-tuned diffusion planner on the CrowdNav validation split.

Reproduces the "Backbone + Ours" row of Table I (CrowdNav) when run against the
pre-trained multi-reward checkpoint shipped with this repository.

Example:
    # Reproduce paper numbers (CrowdNav, Backbone + Ours)
    python test.py \
        --config configs/crowdnav_eval.yaml \
        --ckpt checkpoints/ddpo_final/multi_reward_paper.pkl \
        --save runs/test_paper \
        --device 0

The script prints the eight metrics reported in the paper (ADE/FDE, collision
rate (== col_GT), collision cost, jerk, miss rate (== 1 - success rate),
time-to-collision, jerk-rate).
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


def main(args, cfg, ckpt_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state_dict = torch.load(ckpt_path, map_location="cpu")

    datamodule = DataModule_CrowdNav(args, cfg)

    forecaster = Default_Forecaster(args, cfg)
    forecaster.load_state_dict(state_dict["forecaster"])
    forecaster.to(device).eval()

    planner = Default_Planner(args, cfg)
    planner.load_state_dict(state_dict["planner"])
    planner.to(device).eval()

    Trainer = method_factory(args.method)(
        args, cfg, planner, forecaster, datamodule,
        logger=None, viz_dir=args.save,
    )
    Trainer.test(test_name=ckpt_path, viz=args.viz, print_pred=False)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/crowdnav_eval.yaml")
    parser.add_argument("--ckpt", type=str, required=True,
                        help="path to DDPO snapshot (.pkl) to evaluate")
    parser.add_argument("--save", type=str, default="runs/test",
                        help="directory used as viz_dir if --viz is set")
    parser.add_argument("--method", type=str, default="original_ddpo_trainer")
    parser.add_argument("--device", type=str, default="0",
                        help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--viz", action="store_true",
                        help="save trajectory plots for each validation batch")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    # The base trainer reads `args.ckpt` to optionally restore an in-progress
    # training snapshot. We load the snapshot ourselves in main(), so detach
    # the ckpt path from args before constructing the trainer.
    ckpt_path = args.ckpt
    args.ckpt = None

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    if isinstance(cfg["trainer"]["lr"], str):
        cfg["trainer"]["lr"] = float(cfg["trainer"]["lr"])

    pl.seed_everything(cfg["seed"], workers=True)
    main(args, cfg, ckpt_path)
