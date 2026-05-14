import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from policy.planner_encoder import Planner_encoder 
from policy.planner_diffusion import Planner_diffusion 

class Default_Planner(nn.Module):
    def __init__(self, args, cfg) -> None:
        super().__init__()
        self.args = args
        self.cfg = cfg
        self.horizon = self.cfg["model"]["horizon"]
        self.history = self.cfg["model"]["history"]
        self.planner_encoder = Planner_encoder(horizon=self.horizon, history=self.history)
        self.planner_diffusion = Planner_diffusion()

        if cfg['trainer']['ckpt_plan_enc'] is not None:
            if cfg['trainer']['ckpt_plan_enc'] == 'None':
                pass
            else:
                print("pretrained planner_encoder loaded")
                planner_encoder_state_dict = torch.load(cfg['trainer']['ckpt_plan_enc'])
                self.planner_encoder.load_state_dict(planner_encoder_state_dict)

            
        else:
            raise ValueError("Please check config file and add plan_enc path") 
        
        if cfg['trainer']['ckpt_plan_diff'] is not None:
            if cfg['trainer']['ckpt_plan_diff'] == 'None':
                pass
            else:
                print("pretrained planner_diffusion loaded")
                planner_diffusion_state_dict = torch.load(cfg['trainer']['ckpt_plan_diff'])
                self.planner_diffusion.load_state_dict(planner_diffusion_state_dict)
        else:
            raise ValueError("Please check config file and add plan_diff path")  


    def forward(self, ):
        raise NotImplementedError