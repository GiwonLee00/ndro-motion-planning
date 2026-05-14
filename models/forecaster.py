import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

# sys.path.append('/mnt/ssd2/giwon/Planner_game/crowd_nav')
# import utils

from policy.forecast_attn import ForecastNetworkAttention

class Default_Forecaster(nn.Module):
    """ Policy network for imitation learning """
    def __init__(self, args, cfg):
        super().__init__()
        self.args = args
        self.cfg = cfg
        self.horizon = self.cfg["model"]["horizon"]
        self.history = self.cfg["model"]["history"]
        self.forecaster = ForecastNetworkAttention(history=self.history, horizon=self.horizon)

        if cfg['trainer']['ckpt_forecast'] is not None:
            if cfg['trainer']['ckpt_forecast'] == 'None':
                pass
            else:
                print("pretrained forecaster loaded")
                forecaster_state_dict = torch.load(cfg['trainer']['ckpt_forecast'])
                self.forecaster.load_state_dict(forecaster_state_dict)

        else:
        
            raise ValueError("Please check config file and add forecaster path") 


    def forward(self, ):
        raise NotImplementedError
        

