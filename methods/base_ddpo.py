"""Base trainer shared by the DDPO-PP variants.

Handles optimizer/scheduler construction, snapshot save/restore, and stashes the
dataloaders + config. The reward-based fine-tuning loop lives in
``methods.original_ddpo``.
"""

import inspect

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ExponentialLR


class base_trainer:
    def __init__(self, args, cfg, planner, forecaster, datamodule, logger, viz_dir):
        self.args = args
        self.cfg = cfg
        self.planner = planner
        self.forecaster = forecaster
        self.datamodule = datamodule
        self.logger = logger
        self.viz_dir = viz_dir

        self.current_epoch = 0
        self.global_step = 0

        self.optimizer, self.scheduler = self.configure_optimizer()
        self.train_dataloader = datamodule.return_train_dataloader()
        self.valid_dataloader = datamodule.return_valid_dataloader()

        if getattr(args, "ckpt", None) is not None:
            self.restore_snapshot(args.ckpt)

        # Reward / threshold settings (read once for readability).
        self.return_type = cfg["trainer"]["return_type"]
        self.train_miss_theshold = cfg["trainer"]["train_miss_theshold"]
        self.metric_miss_theshold = cfg["trainer"]["metric_miss_theshold"]
        self.train_col_theshold = cfg["trainer"]["train_col_theshold"]
        self.metric_col_theshold = cfg["trainer"]["metric_col_theshold"]
        self.train_jerk_theshold = cfg["trainer"]["train_jerk_threshold"]
        self.metric_jerk_theshold = cfg["trainer"]["metric_jerk_threshold"]
        self.th_change = cfg["trainer"]["th_change"]
        self.jerk_th_change = cfg["trainer"]["jerk_th_change"]

    def configure_optimizer(self):
        whitelist = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d,
                     nn.MultiheadAttention, nn.LSTM, nn.LSTMCell, nn.GRU, nn.GRUCell)
        blacklist = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                     nn.LayerNorm, nn.Embedding)

        decay, no_decay = set(), set()
        for module_name, module in self.planner.named_modules():
            for param_name, _ in module.named_parameters():
                full = f"{module_name}.{param_name}" if module_name else param_name
                if "bias" in param_name:
                    no_decay.add(full)
                elif "weight" in param_name:
                    if isinstance(module, whitelist):
                        decay.add(full)
                    elif isinstance(module, blacklist):
                        no_decay.add(full)
                else:
                    no_decay.add(full)

        # The four ``_hyper_bias.weight`` tensors live inside ConcatSquashLinear,
        # which is not in ``whitelist``; pull them out of no_decay so they decay.
        for k in (
            "planner_diffusion.diffusion.net.concat1._hyper_bias.weight",
            "planner_diffusion.diffusion.net.linear._hyper_bias.weight",
            "planner_diffusion.diffusion.net.concat4._hyper_bias.weight",
            "planner_diffusion.diffusion.net.concat3._hyper_bias.weight",
        ):
            no_decay.discard(k)

        param_dict = dict(self.planner.named_parameters())
        assert not (decay & no_decay)
        assert not (param_dict.keys() - (decay | no_decay))

        optim_groups = [
            {"params": [param_dict[n] for n in sorted(decay)],
             "weight_decay": self.cfg["trainer"]["weight_decay"]},
            {"params": [param_dict[n] for n in sorted(no_decay)],
             "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(optim_groups, lr=self.cfg["trainer"]["lr"])

        sched_cls = eval(self.cfg["trainer"]["lr_scheduler"])
        sched_kwargs = {"optimizer": optimizer, "gamma": self.cfg["trainer"]["gamma"]}
        scheduler = sched_cls(
            **{k: v for k, v in sched_kwargs.items()
               if k in inspect.signature(sched_cls).parameters}
        )
        return optimizer, scheduler

    def take_snapshot(self, fn_snapshot):
        torch.save(
            {
                "rng_state": torch.get_rng_state(),
                "args": self.args,
                "cfg": self.cfg,
                "planner": self.planner.state_dict(),
                "forecaster": self.forecaster.state_dict(),
                "optim": self.optimizer.state_dict(),
                "current_epoch": self.current_epoch,
                "global_step": self.global_step,
            },
            fn_snapshot,
        )

    def restore_snapshot(self, fn_snapshot):
        state_dict = torch.load(fn_snapshot, map_location="cpu")
        torch.set_rng_state(state_dict["rng_state"])
        self.planner.load_state_dict(state_dict["planner"])
        self.forecaster.load_state_dict(state_dict["forecaster"])
        self.optimizer.load_state_dict(state_dict["optim"])
        self.current_epoch = state_dict["current_epoch"]
        self.global_step = state_dict["global_step"]
