import logging
import torch
from torch.utils.data import Dataset
from torch.utils.data import Subset
# torch.manual_seed(2020)  

class ForecastDataset(Dataset):

    def __init__(self, data_root, vmin=0.0, 
    horizon=12, history=8, plan_horizon=12):
        '''
        # Assumes planning horizon <= horizon
        '''
        data = torch.load(data_root)
        robot_data = data[0]
        human_data = data[1]
        action_data = data[2]
        value_data = data[3]
        len = 340869
        pos_seq = torch.zeros(len, horizon, 2)
        neg_seq = torch.zeros(len, horizon, human_data.size(1), 2)
        new_robot_data = torch.zeros(len, 6)
        new_human_data = torch.zeros(len, human_data.size(1), 4)
        new_action_data = torch.zeros(len, 2)
        # breakpoint()
        new_value_data = torch.zeros(len,1)
        # neg_mask = torch.ones(human_data.size(0), horizon, human_data.size(1), 2)
        
        pos_hist = torch.zeros(len, history, 2)
        neg_hist = torch.zeros(len, history, human_data.size(1), 2)
        
        num_humans = human_data.size(1)
        
        # remove samples at the end of episodes
        vx = robot_data[1:, 2]
        dx = robot_data[1:, 0] - robot_data[:-1, 0]
        diff = dx - vx * 0.25
        idx_done = (diff.abs() > 1e-6).nonzero(as_tuple=False)
        
        start_state = torch.Tensor([0, -4, 0.0, 0.0, 0, 4.0])
        idx_start = (torch.linalg.norm(robot_data-start_state, dim=1) < 1e-5).nonzero(as_tuple=False)
        
        idx_start = [int(x) for x in idx_start[:, 0]]
        idx_start.append(robot_data.size(0))
        
        
        cur_count = 0
        # new_value_data = []
        for start_idx, end_idx in zip(idx_start[:-1], idx_start[1:]):
            # print(human_data[start_idx, :, :2].shape)
            human_history = human_data[start_idx, :, :2].repeat(history, 1, 1)   
            robot_history = robot_data[start_idx, :2].repeat(history, 1)           # 처음 start idx에 있는 로봇의 상태 가져옴. 이걸 동일하게 repeat해서 8개 만큼 만들어줌.
            
            for idx in range(start_idx, end_idx - horizon):
                human_future = human_data[idx+1:idx+horizon+1, :, :2]
                robot_future = robot_data[idx+1:idx+horizon+1, :2]
       
                human_history = torch.roll(human_history, -1, 0)
                human_history[-1] = human_data[idx, :, :2]
                
                robot_history = torch.roll(robot_history, -1, 0)
                robot_history[-1] = robot_data[idx, :2]       
                
                new_robot_data[cur_count] = robot_data[idx]
                new_human_data[cur_count] = human_data[idx]
                new_action_data[cur_count] = action_data[idx]
                new_value_data[cur_count] = value_data[idx]
                
                neg_hist[cur_count] = human_history
                pos_hist[cur_count] = robot_history
                neg_seq[cur_count] = human_future
                pos_seq[cur_count] = robot_future
                
                # new_value_data.append(value_data[idx])
                cur_count += 1
        # breakpoint()
        # remove bad experience for imitation
        mask = (new_value_data > vmin).squeeze()
        pos_seq = pos_seq[:, :plan_horizon, :]

        self.robot_state = new_robot_data[mask]
        self.human_state = new_human_data[mask]
        self.action_target = new_action_data[mask]
        self.pos_state = pos_seq[mask]
        self.neg_state = neg_seq[mask]
        self.pos_hist = pos_hist[mask]
        self.neg_hist = neg_hist[mask]
        # breakpoint()
     
    def __len__(self):
        return self.robot_state.size(0)

    def __getitem__(self, idx):
        return self.robot_state[idx], self.human_state[idx], self.action_target[idx], \
                self.pos_state[idx], self.neg_state[idx], self.pos_hist[idx], self.neg_hist[idx]

def worker_init_fn(worker_id):
    torch.cuda.empty_cache()

def split_dataset(dataset, validation_split=0.3, is_random=False):

    dataset_size = len(dataset)
    split = int(validation_split * dataset_size)

    if is_random:
        indices = torch.randperm(dataset_size)
    else:
        indices = torch.arange(dataset_size)

    train_indices, valid_indices = indices[:(dataset_size-split)], indices[-split:]
    #breakpoint()

    train_dataset = Subset(dataset, train_indices)
    valid_dataset = Subset(dataset, valid_indices)

    return train_dataset, valid_dataset
