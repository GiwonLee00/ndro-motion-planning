"""DDPO-PP trainer for diffusion-based motion planning.

Implements the reinforcement-learning fine-tuning loop described in
"Non-differentiable Reward Optimization for Diffusion-based Autonomous Motion
Planning" (IROS 2025), including the reward-weighted dynamic-thresholding scheme
that addresses sparse rewards.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from methods.base_ddpo import base_trainer


class original_ddpo_trainer(base_trainer):
    # ------------------------------------------------------------------
    # Reward computation (Sec. III-D / III-E of the paper).
    # ------------------------------------------------------------------
    def get_return(
        self,
        plans_sampled,
        plans_gt,
        forecasts,
        plan_horizon,
        col_threshold=None,
        miss_threshold=None,
        jerk_threshold=None,
        robot_pos=None,
        human_pos=None,
        train_mode=False,
    ):
        """Compute the reward signal R for a batch of generated plans.

        Returns ``(return_, ade, fde, is_col, col_cost, jerk, miss_rate,
        time_to_col, jerk_rate)``. ``return_`` is the scalar batched reward
        selected by ``cfg.trainer.return_type``; the remaining tensors are
        per-sample metrics used for logging and ablation tables.
        """
        device = plans_sampled.device

        if col_threshold is None:
            col_threshold = self.metric_col_theshold
        if miss_threshold is None:
            miss_threshold = self.metric_miss_theshold
        if jerk_threshold is None:
            jerk_threshold = self.metric_jerk_theshold

        # --- 1. Collision rate (is_col) ----------------------------------
        distances = torch.linalg.norm(plans_sampled.unsqueeze(1) - forecasts, dim=-1)
        if train_mode and self.th_change:
            col_threshold_curr = self._tune_threshold_majority(
                distances, col_threshold, low=1 / 5, high=4 / 5, condition="below"
            )
        else:
            col_threshold_curr = col_threshold

        is_col = distances < col_threshold_curr
        is_col = is_col.reshape(-1, forecasts.shape[-3] * plan_horizon)
        is_col = (torch.sum(is_col, dim=-1) > 0)

        # --- 2. Collision cost (differentiable Huber-like) ---------------
        eps = 0.2
        # NOTE: distances is reused below; clone to avoid mutating it.
        d = distances.clone()
        l1_mask = d < col_threshold
        l2_mask = (d > col_threshold) & (d < col_threshold + eps)
        d = d - col_threshold
        l1_loss = torch.sum((-d + eps / 2) * l1_mask, dim=-1)
        l2_loss = torch.sum((d - eps) ** 2 / (2 * eps) * l2_mask, dim=-1)
        col_cost = torch.max(l1_loss + l2_loss, dim=-1)[0]

        # --- 3. ADE / FDE ------------------------------------------------
        future = plans_gt.unsqueeze(0)
        errors = torch.linalg.norm(plans_sampled - future, dim=-1)
        ade = torch.mean(errors, dim=-1).permute(1, 0).squeeze(1)
        fde = errors[:, :, -1].permute(1, 0).squeeze(1)

        # --- 4. Miss rate (== 1 - success rate) --------------------------
        if train_mode and self.th_change:
            distance_to_ref = torch.linalg.norm(plans_sampled - plans_gt, dim=-1)[:, -1]
            miss_threshold_curr = self._tune_miss_threshold(
                distance_to_ref, miss_threshold
            )
            miss_rate = distance_to_ref > miss_threshold_curr
        else:
            distance_to_ref = torch.linalg.norm(plans_sampled - plans_gt, dim=-1)[:, -1]
            miss_rate = distance_to_ref > miss_threshold

        # --- 5. Jerk / jerk-rate ----------------------------------------
        timestep = 0.4  # CrowdNav fixed dt
        v_x = torch.diff(plans_sampled[:, :, 0], dim=1) / timestep
        v_y = torch.diff(plans_sampled[:, :, 1], dim=1) / timestep
        a_x = torch.diff(v_x, dim=1) / timestep
        a_y = torch.diff(v_y, dim=1) / timestep
        j_x = torch.diff(a_x, dim=1) / timestep
        j_y = torch.diff(a_y, dim=1) / timestep
        jerk_tmp = torch.sqrt(torch.square(j_x) + torch.square(j_y)).abs()
        jerk = torch.mean(jerk_tmp, dim=-1)

        if train_mode and self.jerk_th_change:
            jerk_threshold_curr = self._tune_jerk_threshold(jerk, jerk_threshold)
            jerk_rate = jerk > jerk_threshold_curr
        else:
            jerk_rate = jerk > jerk_threshold

        # --- 6. Time-to-collision (per-sample, lower-bounded at 12.5s) ---
        xij = plans_sampled.unsqueeze(1) - forecasts                     # (B, N, T, 2)
        plan_for_dev = torch.cat([robot_pos.unsqueeze(1), plans_sampled], dim=1)
        forecast_for_dev = torch.cat([human_pos.unsqueeze(2), forecasts], dim=2)
        ev_v_x = torch.diff(plan_for_dev[:, :, 0], dim=1) / timestep
        ev_v_y = torch.diff(plan_for_dev[:, :, 1], dim=1) / timestep
        sv_v_x = torch.diff(forecast_for_dev[:, :, :, 0], dim=-1) / timestep
        sv_v_y = torch.diff(forecast_for_dev[:, :, :, 1], dim=-1) / timestep
        rel_v_x = ev_v_x.unsqueeze(1) - sv_v_x
        rel_v_y = ev_v_y.unsqueeze(1) - sv_v_y
        vij = torch.cat([rel_v_x.unsqueeze(-1), rel_v_y.unsqueeze(-1)], dim=-1)
        x_norm = torch.linalg.norm(xij, dim=-1)
        under = torch.sum(xij * vij, dim=-1)
        total_ttc = -(x_norm / under)
        if not total_ttc.is_floating_point():
            total_ttc = total_ttc.float()
        total_ttc[total_ttc < 0] = 1000
        total_ttc = total_ttc.amin(dim=-1).amin(dim=-1)
        total_ttc[total_ttc > 12.5] = 12.5
        time_to_col = total_ttc

        # --- 7. Pick the actual reward used for the policy gradient ------
        return_ = self._build_return(
            is_col, miss_rate, jerk, jerk_rate, col_cost, ade, fde, time_to_col
        )

        return return_, ade, fde, is_col, col_cost, jerk, miss_rate, time_to_col, jerk_rate

    def _build_return(self, is_col, miss_rate, jerk, jerk_rate, col_cost,
                      ade, fde, time_to_col):
        """Compose the scalar reward from individual metric tensors.

        Reward types we support map 1:1 to the configurations that appear in
        Tables I-IV of the paper. The "multi-reward" formulation reported in
        the main table is ``col0_4_miss0_5_jerkrate0_1``.
        """
        rt = self.return_type
        if rt == "ade":
            return ade
        if rt == "fde":
            return fde
        if rt == "col_cost":
            return col_cost
        if rt == "col":
            return is_col.float()
        if rt == "miss_rate":
            return miss_rate.float()
        if rt == "jerk":
            return jerk
        if rt == "jerk_rate":
            return jerk_rate.float()
        if rt == "time_to_col":
            return 1 / time_to_col
        if rt == "col0_4_miss0_5_jerkrate0_1":  # paper's main multi-reward
            return (is_col.float() * 0.4
                    + miss_rate.float() * 0.5
                    + jerk_rate.float() * 0.1)
        if rt == "col0_4_miss0_5_jerk0_1":
            return is_col.float() * 0.4 + miss_rate.float() * 0.5 + jerk * 0.1
        raise KeyError(f"unsupported return_type: {rt}")

    # ------------------------------------------------------------------
    # Dynamic thresholding (Algorithm 1).
    # ------------------------------------------------------------------
    @staticmethod
    def _tune_threshold_majority(distances, init_threshold, low, high, condition):
        """Adjust ``init_threshold`` so that the per-sample binary metric falls
        between ``low`` and ``high`` fraction of the batch. ``condition``
        controls whether "below threshold" or "above threshold" counts as
        positive.
        """
        threshold = init_threshold
        up_loop = down_loop = 0
        up_grad = down_grad = 3
        for _ in range(64):  # safety cap
            if condition == "below":
                m = distances < threshold
                m = m.reshape(-1, m.shape[-2] * m.shape[-1])
                pos = (torch.sum(m, dim=-1) > 0).sum()
            else:
                pos = (distances > threshold).sum()
            n = distances.shape[0]
            if pos < n * low:
                threshold += threshold / up_grad
                up_loop += 1
                if up_loop % 5 == 0:
                    up_grad += 2
                    up_loop = 0
            elif pos > n * high:
                threshold -= threshold / down_grad
                down_loop += 1
                if down_loop % 5 == 0:
                    down_grad += 2
                    down_loop = 0
            else:
                break
        return threshold

    @staticmethod
    def _tune_miss_threshold(distance_to_ref, init_threshold):
        threshold = init_threshold
        up_loop = down_loop = 0
        up_grad = down_grad = 3
        for _ in range(64):
            pos = (distance_to_ref > threshold).sum()
            n = distance_to_ref.shape[0]
            if pos > n * 4 / 5:
                threshold += threshold / up_grad
                up_loop += 1
                if up_loop % 5 == 0:
                    up_grad += 2
                    up_loop = 0
            elif pos < n * 1 / 5:
                threshold -= threshold / down_grad
                down_loop += 1
                if down_loop % 5 == 0:
                    down_grad += 2
                    down_loop = 0
            else:
                break
        return threshold

    @staticmethod
    def _tune_jerk_threshold(jerk, init_threshold):
        threshold = init_threshold
        up_loop = down_loop = 0
        up_grad = down_grad = 3
        for _ in range(64):
            pos = (jerk > threshold).sum()
            n = jerk.shape[0]
            if pos > n * 3 / 5:
                threshold += threshold / up_grad
                up_loop += 1
                if up_loop % 5 == 0:
                    up_grad += 2
                    up_loop = 0
            elif pos < n * 2 / 5:
                threshold -= threshold / down_grad
                down_loop += 1
                if down_loop % 5 == 0:
                    down_grad += 2
                    down_loop = 0
            else:
                break
        return threshold

    # ------------------------------------------------------------------
    # DDPO sampling / log-prob bookkeeping.
    # ------------------------------------------------------------------
    def ddim_with_logprob(self, planning_GT, human_GT, feat_x_encoded,
                          robot_pos, human_pos):
        latents, log_probs = self.planner.planner_diffusion.generate_ddpo(
            None, None, planning_GT.shape[-2],
            sample=1, bestof=True,
            flexibility=self.cfg["model"]["flexibility"],
            sampling=self.cfg["model"]["sampling_method"],
            step=self.cfg["model"]["step"],
            eta=self.cfg["model"]["eta"],
            encoded_x=feat_x_encoded,
            forecast_gradient=self.cfg["trainer"]["forecaster_has_gradient"],
        )

        step = self.cfg["model"]["step"]
        final_t = 100 - step * int(100 / step)

        with torch.no_grad():
            return_, *_ = self.get_return(
                latents[100 - step * int(100 / step)],
                planning_GT, human_GT, planning_GT.shape[-2],
                col_threshold=self.train_col_theshold,
                miss_threshold=self.train_miss_theshold,
                jerk_threshold=self.train_jerk_theshold,
                robot_pos=robot_pos, human_pos=human_pos,
                train_mode=True,
            )

            logprob_list, timesteps_list = [], []
            for t in latents.keys():
                if t == final_t:
                    break
                logprob_list.append(log_probs[t])
                timesteps_list.append(t)

            timesteps = torch.tensor(timesteps_list)
            log_probs = torch.stack(logprob_list)

        return latents, log_probs, return_, timesteps

    # ------------------------------------------------------------------
    # Sample collection (outer loop of DDPO).
    # ------------------------------------------------------------------
    def get_sample_dict(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.forecaster.forecaster.eval()
        self.planner.eval()

        samples = []
        last_batch_size = 0
        n_batches = len(self.train_dataloader)

        for idx, batch in enumerate(tqdm(self.train_dataloader,
                                         desc=f"Sampling Ep{self.current_epoch}")):
            (robot_states, human_states, _action_targets,
             pos_seeds, neg_seeds, _pos_hist, neg_hist) = batch
            neg_hist = neg_hist.permute([0, 2, 1, 3])
            neg_seeds = neg_seeds.permute([0, 2, 1, 3])

            human_history = torch.cat(
                [neg_hist, human_states[:, :, :2].unsqueeze(2)], dim=2
            )

            with torch.no_grad():
                vel_forecasts, _ = self.forecaster.forecaster(human_history.to(device))
                forecasts = human_states[:, :, :2].unsqueeze(2).to(device) \
                    + torch.cumsum(vel_forecasts, dim=2)

                encoded_x = self.planner.planner_encoder(
                    robot_states.to(device),
                    human_history.to(device),
                    forecasts.to(device),
                )
                latents, old_log_probs, rewards, timesteps = self.ddim_with_logprob(
                    pos_seeds.to(device), neg_seeds.to(device),
                    feat_x_encoded=encoded_x,
                    robot_pos=robot_states[:, :2].to(device),
                    human_pos=human_states[:, :, :2].to(device),
                )
                latents = torch.stack(list(latents.values()), dim=1)

                advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
                timesteps = timesteps.repeat(latents.shape[0], 1)
                old_log_probs = old_log_probs.permute(1, 0)

                samples.append({
                    "latents":       latents[:, :-1].to(device),
                    "next_latents":  latents[:, 1:].to(device),
                    "old_log_probs": old_log_probs.to(device),
                    "reward":        rewards.to(device),
                    "advantages":    advantages.to(device),
                    "encoded_x":     encoded_x.to(device),
                    "timesteps":     timesteps.to(device),
                })

            if idx + 1 == n_batches:
                last_batch_size = robot_states.shape[0]
            if robot_states.shape[0] == 1:
                raise ValueError(
                    "Last batch size is 1; per-sample reward normalization is "
                    "undefined for a batch of one. Adjust batch size or dataset "
                    "subsampling so the final batch is at least 2."
                )

        samples = {k: torch.cat([s[k] for s in samples]) for k in samples[0]}
        return samples, last_batch_size

    # ------------------------------------------------------------------
    # Inner loop: policy-gradient update over collected samples.
    # ------------------------------------------------------------------
    def run_one_inner_loop(self, samples_batched):
        self.planner.planner_diffusion.train()

        for sample in tqdm(samples_batched,
                           desc=f"Inner loop Ep{self.current_epoch}"):
            self.global_step += 1
            loss_per_step = 0
            total_batch_size, num_timesteps = sample["timesteps"].shape
            self.total_number_of_sample += total_batch_size

            for j in range(num_timesteps):
                noise_pred = self.planner.planner_diffusion.diffusion.get_next_denoised_sample(
                    self.cfg["model"]["horizon"],
                    sample["encoded_x"],
                    point_dim=2,
                    flexibility=0.025,
                    sampling="ddim",
                    step=1,
                    current_timestep=sample["timesteps"][:, j],
                    x_t=sample["latents"][:, j],
                )

                current_log_prob = self.planner.planner_diffusion.diffusion.get_logprob_from_noise_pred(
                    model_output=noise_pred,
                    current_timestep=sample["timesteps"][:, j],
                    x_t=sample["latents"][:, j],
                    prev_sample=sample["next_latents"][:, j],
                    step=1,
                    flexibility=0.025,
                )

                advantages = torch.clamp(sample["advantages"], -5, 5)
                clip_range = 1e-4
                ratio = torch.exp(current_log_prob - sample["old_log_probs"][:, j])
                unclipped = -advantages * ratio
                clipped = -advantages * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
                loss = torch.mean(torch.maximum(unclipped, clipped))

                loss_per_step += loss / num_timesteps
                self.loss_per_epoch += loss / num_timesteps
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

            if self.logger is not None:
                self.logger.add_scalar("train/loss_step", loss_per_step, self.global_step)

    # ------------------------------------------------------------------
    # Outer-loop training driver.
    # ------------------------------------------------------------------
    def fit(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch_size = self.cfg["dataset"]["batch_size"]["train"]

        self.forecaster.forecaster.eval()
        self.global_step = 0
        self.validate(finetune=False)

        while self.current_epoch < self.args.max_epochs:
            self.total_number_of_sample = 0
            self.loss_per_epoch = 0
            print(f"Outer Epoch: {self.current_epoch}")

            samples, _last_batch_size = self.get_sample_dict()
            total_batch_size, num_timesteps = samples["timesteps"].shape

            # Shuffle samples along batch dim, then along time dim.
            perm = torch.randperm(total_batch_size, device=device)
            samples = {k: v[perm] for k, v in samples.items()}
            perms = torch.stack(
                [torch.randperm(num_timesteps) for _ in range(total_batch_size)]
            )
            for k in ("latents", "next_latents"):
                samples[k] = samples[k][torch.arange(total_batch_size)[:, None], perms, :, :]
            for k in ("old_log_probs", "timesteps"):
                samples[k] = samples[k][torch.arange(total_batch_size)[:, None], perms]

            # Reshape into minibatches.
            front, back = {}, {}
            for k, v in samples.items():
                full = v.shape[0] // batch_size
                rem = v.shape[0] % batch_size
                front[k] = v[:full * batch_size].reshape(-1, batch_size, *v.shape[1:])
                back[k] = v[full * batch_size:].reshape(rem, *v.shape[1:])
            batched = [dict(zip(front, x)) for x in zip(*front.values())]
            batched.append(back)

            self.run_one_inner_loop(batched)
            self.scheduler.step()

            # Snapshot + log.
            if self.logger is not None:
                ckpt_fn = (
                    f"statedicts_ep{self.current_epoch}_step{self.global_step}_"
                    f"{self.cfg['trainer']['metric']}.pkl"
                )
                ckpt_fn = Path(self.logger.log_dir) / Path(ckpt_fn)
                self.take_snapshot(ckpt_fn)
                self.logger.add_scalar(
                    "train/learning_rate_epoch",
                    self.optimizer.param_groups[0]["lr"], self.global_step,
                )
                if self.total_number_of_sample > 0:
                    self.logger.add_scalar(
                        "train/loss_epoch",
                        self.loss_per_epoch / self.total_number_of_sample,
                        self.global_step,
                    )

            if self.total_number_of_sample > 0:
                print(f"Epoch: {self.current_epoch}, "
                      f"Loss: {self.loss_per_epoch / self.total_number_of_sample}")
            self.validate(finetune=True)
            self.current_epoch += 1

    # ------------------------------------------------------------------
    # Validation / Test.
    # ------------------------------------------------------------------
    def validate(self, finetune=None, is_test=False, viz=False, print_pred=True):
        """When ``is_test=True`` returns the eight metrics used in Table I.

        When ``is_test=False`` it logs ddim metrics to tensorboard (during
        training or initial baseline evaluation).
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.forecaster.forecaster.eval()
        self.planner.eval()

        tot = {k: 0.0 for k in (
            "ade", "fde", "col", "cost", "jerk", "miss", "ttc", "jerkrate"
        )}
        length = 0
        drawn = False

        for batch in tqdm(self.valid_dataloader, desc="Validation"):
            (robot_states, human_states, _action_targets,
             pos_seeds, neg_seeds, _pos_hist, neg_hist) = batch
            robot_states = robot_states.to(device)
            human_states = human_states.to(device)
            pos_seeds = pos_seeds.to(device)
            neg_seeds = neg_seeds.to(device)
            neg_hist = neg_hist.to(device)
            neg_hist = neg_hist.permute([0, 2, 1, 3])
            neg_seeds = neg_seeds.permute([0, 2, 1, 3])
            human_history = torch.cat(
                [neg_hist, human_states[:, :, :2].unsqueeze(2)], dim=2
            )

            with torch.no_grad():
                vel_forecasts, _ = self.forecaster.forecaster(human_history)
                forecasts = human_states[:, :, :2].unsqueeze(2) \
                    + torch.cumsum(vel_forecasts, dim=2)

                encoded_x = self.planner.planner_encoder(
                    robot_states, human_history, forecasts
                )
                plan = self.planner.planner_diffusion.generate_diffusion(
                    None, None,
                    num_points=self.cfg["model"]["horizon"],
                    sample=self.cfg["model"]["sample_number"],
                    bestof=True,
                    sampling=self.cfg["test"]["sampling_method"],
                    step=self.cfg["test"]["step"],
                    encoded_x=encoded_x,
                )

                _, ade, fde, col, cost, jerk, miss, ttc, jerkrate = self.get_return(
                    plan, pos_seeds, neg_seeds, pos_seeds.shape[-2],
                    robot_pos=robot_states[:, :2],
                    human_pos=human_states[:, :, :2],
                )

            tot["ade"] += float(ade.sum())
            tot["fde"] += float(fde.sum())
            tot["col"] += float(col.sum())
            tot["cost"] += float(cost.sum())
            tot["jerk"] += float(jerk.sum())
            tot["miss"] += float(miss.sum())
            tot["ttc"] += float(ttc.sum())
            tot["jerkrate"] += float(jerkrate.sum())
            length += robot_states.shape[0]

            if viz and not drawn:
                self._viz_batch(plan, pos_seeds, forecasts, neg_seeds,
                                human_states, robot_states, finetune)
                drawn = True

        metrics = {k: v / max(length, 1) for k, v in tot.items()}

        if is_test:
            print(f"length_final: {length}")
            return (metrics["ade"], metrics["fde"], metrics["col"], metrics["cost"],
                    metrics["jerk"], metrics["miss"], metrics["ttc"], metrics["jerkrate"])

        if self.logger is not None:
            tag = "DDPO_ddim" if finetune else "MID_ddim"
            for name, val in metrics.items():
                self.logger.add_scalar(f"val/{tag}_{name}_epoch", val, self.global_step)
            for name, val in metrics.items():
                print(f"{tag} {name}: {val}")
        return None

    def test(self, test_name=None, viz=False, print_pred=True):
        ade, fde, col, cost, jerk, miss, ttc, jerkrate = self.validate(
            finetune=False, is_test=True, viz=viz, print_pred=print_pred
        )
        success_rate = 1.0 - miss
        print(f"Test results for: {test_name}")
        print(f"  collision rate : {col:.4f}    (Safety, lower is better)")
        print(f"  success rate   : {success_rate:.4f}    (Effectiveness, higher is better)")
        print(f"  ADE            : {ade:.4f}    (Conventional, lower is better)")
        print(f"  FDE            : {fde:.4f}")
        print(f"  collision cost : {cost:.4f}")
        print(f"  jerk           : {jerk:.4f}")
        print(f"  miss rate      : {miss:.4f}")
        print(f"  time-to-col    : {ttc:.4f}")
        print(f"  jerk rate      : {jerkrate:.4f}")
        return {
            "collision_rate": col,
            "success_rate": success_rate,
            "ade": ade,
            "fde": fde,
            "collision_cost": cost,
            "jerk": jerk,
            "miss_rate": miss,
            "time_to_col": ttc,
            "jerk_rate": jerkrate,
        }

    # ------------------------------------------------------------------
    # Optional visualisation (used when --viz is passed).
    # ------------------------------------------------------------------
    def _viz_batch(self, plan, pos_seeds, forecasts, neg_seeds,
                   human_states, robot_states, finetune):
        if self.viz_dir is None:
            return
        os.makedirs(self.viz_dir, exist_ok=True)
        # Plot only the first 8 scenes to keep things fast.
        for b in range(min(8, plan.shape[0])):
            plt.figure(figsize=(6, 6))

            # Plan vs GT.
            p = plan.cpu()[b]
            plt.plot(p[:, 0], p[:, 1], "-o", label="plan", linewidth=1, markersize=3)
            g = pos_seeds.cpu()[b]
            plt.plot(g[:, 0], g[:, 1], "-o", label="GT", linewidth=2, markersize=3)

            # Surrounding agents.
            for h in range(forecasts.shape[1]):
                fc = forecasts.cpu()[b, h]
                ns = neg_seeds.cpu()[b, h]
                plt.plot(fc[:, 0], fc[:, 1], "--", linewidth=1)
                plt.plot(ns[:, 0], ns[:, 1], ":", linewidth=1)

            rp = robot_states.cpu()[b, :2]
            plt.plot(rp[0], rp[1], "*", markersize=12)

            plt.title(f"Batch idx {b} - step {self.global_step}")
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(
                self.viz_dir,
                f"plan_idx{b}_step{self.global_step}.png"
            ))
            plt.close()
