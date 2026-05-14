import torch
from torch.utils.data import DataLoader
from torch.utils.data import RandomSampler, Subset

from .dataset_crowdnav import ForecastDataset
from .dataset_crowdnav import split_dataset

class DataModule_CrowdNav():
    def __init__(self, args, cfg) -> None:
        self.args = args
        self.cfg = cfg

        horizon, history, plan_horizon = 8,8,8
        dataset = ForecastDataset(cfg['dataset']['data_dir'], horizon=horizon, history=history, plan_horizon=plan_horizon)
        
        validation_split = 0.5
        is_random = False
        self.train_dataset, self.valid_dataset = split_dataset(dataset, validation_split=validation_split, is_random=is_random)
        del dataset

        if cfg['dataset']['limit_size']['train'] < 1:
            train_sampler = RandomSampler(self.train_dataset, num_samples=int(len(self.train_dataset)*cfg['dataset']['limit_size']['train']))
            cfg['dataset']['shuffle'] = False
        else:
            train_sampler = None
        if cfg['dataset']['limit_size']['val'] < 1:
            data_num = int(len(self.valid_dataset) * cfg['dataset']['limit_size']['val'])
            sub_indices = torch.arange(data_num)
            self.valid_dataset = Subset(self.valid_dataset, sub_indices)


        self.train_dataloader = DataLoader(self.train_dataset, 
                                           batch_size=cfg['dataset']['batch_size']['train'], 
                                           shuffle=cfg['dataset']['shuffle'],   
                                           num_workers=cfg['dataset']['num_workers'],
                                           pin_memory=cfg['dataset']['pin_memory'],
                                           persistent_workers=cfg['dataset']['persistent_workers'],
                                           sampler=train_sampler)
        self.valid_dataloader = DataLoader(self.valid_dataset, 
                                           batch_size=cfg['dataset']['batch_size']['val'], 
                                           shuffle=False,
                                           num_workers=cfg['dataset']['num_workers'],
                                           pin_memory=cfg['dataset']['pin_memory'],
                                           persistent_workers=cfg['dataset']['persistent_workers'])

    def return_train_dataloader(self):
        return self.train_dataloader
    
    def return_valid_dataloader(self):
        return self.valid_dataloader