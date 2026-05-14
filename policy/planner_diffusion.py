import torch.nn as nn

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from modules.denoiser import TransformerConcatLinear
from modules.diffusion import DiffusionTraj, VarianceSchedule

class Planner_diffusion(nn.Module):
    def __init__(self, num_human=5, hidden_dim=64, horizon=12, history = 8, plan_horizon=12, 
            use_forecast=True, gamma=0.90):
        super().__init__()

        diffnet = "TransformerConcatLinear"   
        self.diffnet = eval(diffnet)  
        self.gamma = gamma
        encoder_dim = 256  
        tf_layer = 3       
        self.diffusion = DiffusionTraj(
            net = self.diffnet(point_dim=2, context_dim=encoder_dim, tf_layer=tf_layer, residual=False),      
            var_sched = VarianceSchedule(
                num_steps=100,
                beta_T=5e-2,
                mode='linear'
            )
        )
    
    def get_loss(self, planning_GT, feat_x_encoded):
        loss = self.diffusion.get_loss(planning_GT.cuda(), feat_x_encoded)
        return loss
    
    def generate_ddpo(self, batch, node_type, num_points, sample, bestof, flexibility=0.0, eta=0.7, ret_traj=False, sampling="ddim", step=10, robot_states=None, encoded_x=None, forecast_gradient=None):
        predicted_y_vel_all, log_probs = self.diffusion.sample_traj_logprob(num_points, encoded_x, sample, bestof, flexibility=flexibility, eta=eta, ret_traj=True, sampling=sampling, step=step, forecast_gradient=forecast_gradient)    
        return predicted_y_vel_all[0], log_probs      

    def generate_diffusion(self, batch, node_type, num_points, sample, bestof, flexibility=0.0, ret_traj=False, sampling="ddpm", step=1, encoded_x=None):
        # NOTE: ddim 방식으로 , step 5마다 샘풀링
        plan = self.diffusion.sample_only_one(num_points, encoded_x, sample, bestof, flexibility=flexibility, ret_traj=True, sampling=sampling, step=step)[0]  
        return plan[0] 

    def generate_diffusion_get_all_timestep(self, batch, node_type, num_points, sample, bestof, flexibility=0.0, ret_traj=False, sampling="ddpm", step=1, encoded_x=None):
        # NOTE: ddim 방식으로 , step 5마다 샘풀링
        plan = self.diffusion.sample_only_one(num_points, encoded_x, sample, bestof, flexibility=flexibility, ret_traj=True, sampling=sampling, step=step)[0]  
        return plan