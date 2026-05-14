# Non-differentiable Reward Optimization for Diffusion-based Autonomous Motion Planning

**IROS 2025** &nbsp;|&nbsp; [IEEE Xplore](https://doi.org/10.1109/IROS60139.2025.11247412)

[Giwon Lee](mailto:dlrldnjs@kaist.ac.kr)<sup>\*,1</sup>, &nbsp;
[Daehee Park](mailto:dhpark@dgist.ac.kr)<sup>\*,2</sup>, &nbsp;
[Jaewoo Jeong](mailto:jeong207@kaist.ac.kr)<sup>\*,1</sup>, &nbsp;
[Kuk-Jin Yoon](mailto:kjyoon@kaist.ac.kr)<sup>1</sup>

<sup>1</sup> Department of Mechanical Engineering, KAIST &nbsp;&nbsp;
<sup>2</sup> Department of Electrical Engineering and Computer Science, DGIST
<sup>\*</sup> Equal contribution

---

Reference implementation of the IROS 2025 paper *Non-differentiable Reward Optimization for Diffusion-based Autonomous Motion Planning*.

We fine-tune a diffusion-based motion planner with the DDPO objective and a reward-weighted dynamic-thresholding scheme, so that the planner can be directly optimized for non-differentiable downstream metrics (collision rate, success rate, jerk-rate, …).

This repository contains the **CrowdNav** code path that reproduces the “Backbone + Ours” row of Table I in the paper.

| Metric                    | Paper        | Reproduced |
|---------------------------|--------------|------------|
| Collision rate (↓)        | **0.0150**   | **0.0150** |
| Success rate (↑)          | 0.4931       | 0.5064     |
| ADE (↓)                   | 0.1984       | 0.1943     |

The exact pre-trained checkpoint used for the paper is shipped under [checkpoints/ddpo_final/](checkpoints/ddpo_final/).

---

## 1. Setup

The repository ships an `environment.yaml` that creates a conda environment called **`DDPOPP`**:

```bash
conda env create -f environment.yaml
conda activate DDPOPP
```

Key dependencies: `python=3.8`, `pytorch=2.0.1 (CUDA 11.8)`, `pytorch-lightning==2.3.1`, `tensorboard`, `opencv-python`.

A single NVIDIA GPU (≥10 GB memory) is sufficient. The code was tested on an NVIDIA RTX A6000.

## 2. Repository layout

```
DDPOPP_github/
├── configs/
│   ├── crowdnav_train.yaml      # config used for DDPO fine-tuning
│   └── crowdnav_eval.yaml       # config used for evaluation
├── checkpoints/
│   ├── baseline/                # pre-trained MLE forecaster + diffusion planner
│   │   ├── mle_forecaster.pth
│   │   ├── planner_encoder.pth
│   │   └── planner_diffusion.pth
│   └── ddpo_final/
│       └── multi_reward_paper.pkl   # final DDPO checkpoint (paper numbers)
├── data/
│   └── demonstration/data_imit.pt   # CrowdNav imitation dataset (47 MB)
├── dataset/crowd_nav/           # CrowdNav data loaders
├── methods/                     # base trainer + DDPO trainer
├── models/                      # forecaster / planner wrappers
├── modules/                     # diffusion model building blocks
├── policy/                      # encoder + diffusion-planner networks
├── train.py                     # entry point for DDPO fine-tuning
└── test.py                      # entry point for evaluation
```

## 3. Dataset

The CrowdNav imitation dataset is included directly at `data/demonstration/data_imit.pt`. No external download is required.

## 4. Reproducing the paper numbers (CrowdNav)

```bash
conda activate DDPOPP
python test.py \
    --config configs/crowdnav_eval.yaml \
    --ckpt   checkpoints/ddpo_final/multi_reward_paper.pkl \
    --save   runs/test_paper \
    --device 0
```

Expected console output (last few lines):

```
Test results for: checkpoints/ddpo_final/multi_reward_paper.pkl
  collision rate : 0.0150    (Safety, lower is better)
  success rate   : 0.5064    (Effectiveness, higher is better)
  ADE            : 0.1943    (Conventional, lower is better)
  FDE            : 0.2719
  collision cost : 0.4214
  jerk           : 0.4985
  miss rate      : 0.4936
  time-to-col    : 3.3492
  jerk rate      : 0.3191
```

Numerical differences vs. the table in the paper are within run-to-run variance from cuDNN non-determinism. The collision-rate number (the headline safety metric) matches exactly.

## 5. Training from scratch

To re-run the DDPO fine-tuning starting from the pre-trained MLE backbone:

```bash
python train.py \
    --config   configs/crowdnav_train.yaml \
    --save     runs/crowdnav \
    --exp_name multi_reward \
    --max_epochs 200 \
    --device 0 \
    --logger tensorboard
```

This will

1. Load the pre-trained forecaster + diffusion-planner baselines from `checkpoints/baseline/`.
2. Run the DDPO outer loop (sample collection → reward computation → inner PPO update) for `--max_epochs` epochs.
3. Save a snapshot every epoch to `runs/crowdnav/<exp_name>_<timestamp>/statedicts_ep*.pkl` and stream metrics to TensorBoard.

Monitor progress with:

```bash
tensorboard --logdir runs/crowdnav
```

The model that produced the headline numbers was epoch 187 of the multi-reward run; you should expect comparable performance after ~150-200 epochs.

## 6. Configuration cheatsheet

The most important `cfg.trainer` keys (see `configs/crowdnav_train.yaml`):

| Key                          | Meaning                                                                                       |
|------------------------------|-----------------------------------------------------------------------------------------------|
| `return_type`                | Which reward formulation to use. `col0_4_miss0_5_jerkrate0_1` is the paper’s main multi-reward. Other supported values: `col`, `miss_rate`, `jerk_rate`, `col_cost`, `ade`, `fde`, `time_to_col`. |
| `th_change`                  | Toggle dynamic thresholding for the collision / miss components (Algorithm 1).               |
| `jerk_th_change`             | Toggle dynamic thresholding for the jerk-rate component.                                      |
| `train_col_theshold`         | Initial ε used to binarise collision distances during training.                                |
| `train_miss_theshold`        | Initial ε used to binarise the goal-distance for the success-rate reward.                      |
| `train_jerk_threshold`       | Initial ε used to binarise per-step jerk for the comfort reward.                              |
| `metric_*_theshold`          | Evaluation thresholds; these are kept at the paper-prescribed values and should NOT be changed when reporting numbers. |
| `lr`, `gamma`                | DDPO learning rate (default `1e-9`) and exponential-decay factor.                              |

Switching the reward signal is therefore a config-only change. For example, the “collision-only” single-reward experiment from Table II is reproduced by setting `return_type: 'col'` and `train_col_theshold: 0.6`.

## 7. Method overview

* **Diffusion planner backbone** — a `Planner_encoder` + `Planner_diffusion` pair. The encoder fuses the ego state, the agent histories, and a frozen forecaster's predictions; the diffusion model denoises ego-future trajectories conditioned on this embedding (MID-style decoder).
* **DDPO outer loop** — for every batch we run the diffusion sampler with stored per-step log-probs and score the final sample with the chosen reward.
* **Reward** — a weighted combination of non-differentiable terms (collision rate, success rate, jerk-rate). Each term is binarised with its own threshold.
* **Dynamic thresholding** — when rewards become too sparse (almost all 0 or all 1), the threshold ε is nudged up/down with a decaying step so that the per-batch reward stays close to B/2. This is the key trick from Sec. III-E / Algorithm 1.
* **PPO inner loop** — the per-diffusion-step advantages drive a clipped surrogate update on the diffusion network parameters.

For full details see Sec. III of the paper.

## 8. Citation

```bibtex
@inproceedings{lee2025ddpopp,
  author    = {Lee, Giwon and Park, Daehee and Jeong, Jaewoo and Yoon, Kuk-Jin},
  title     = {Non-differentiable Reward Optimization for Diffusion-based Autonomous Motion Planning},
  booktitle = {2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2025},
}
```

## 9. Acknowledgements

The diffusion backbone is built on top of [MID](https://github.com/Gutianpei/MID) and the game-theoretic baseline of [Kedia et al. 2023](https://arxiv.org/abs/2308.06137); the RL fine-tuning loop adapts [DDPO](https://github.com/kvablack/ddpo-pytorch).
