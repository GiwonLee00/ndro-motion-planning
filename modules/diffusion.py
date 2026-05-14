import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import randn_tensor

class VarianceSchedule(nn.Module):

    def __init__(self, num_steps, mode='linear',beta_1=1e-4, beta_T=5e-2,cosine_s=8e-3):
        super().__init__()
        assert mode in ('linear', 'cosine')
        self.num_steps = num_steps
        self.beta_1 = beta_1
        self.beta_T = beta_T
        self.mode = mode

        # mode = 'linear'
        if mode == 'linear':
            betas = torch.linspace(beta_1, beta_T, steps=num_steps)
        elif mode == 'cosine':
            timesteps = (
            torch.arange(num_steps + 1) / num_steps + cosine_s
            )
            alphas = timesteps / (1 + cosine_s) * math.pi / 2
            alphas = torch.cos(alphas).pow(2)
            alphas = alphas / alphas[0]
            betas = 1 - alphas[1:] / alphas[:-1]
            betas = betas.clamp(max=0.999)

            # NOTE: 여기서 timestep을 추출 
            self.timesteps = timesteps   

        betas = torch.cat([torch.zeros([1]), betas], dim=0)     # Padding
        betas[0] = 6.500e-05    # 이거 내가 추가한 거임. 
        alphas = 1 - betas
        log_alphas = torch.log(alphas)
        for i in range(1, log_alphas.size(0)):  # 1 to T
            log_alphas[i] += log_alphas[i - 1]
        alpha_bars = log_alphas.exp()

        sigmas_flex = torch.sqrt(betas)
        sigmas_inflex = torch.zeros_like(sigmas_flex)
        for i in range(1, sigmas_flex.size(0)):
            sigmas_inflex[i] = ((1 - alpha_bars[i-1]) / (1 - alpha_bars[i])) * betas[i]
        sigmas_inflex = torch.sqrt(sigmas_inflex)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_bars', alpha_bars)
        self.register_buffer('sigmas_flex', sigmas_flex)
        self.register_buffer('sigmas_inflex', sigmas_inflex)

    def get_timesteps(self):
        return self.timesteps

    def uniform_sample_t(self, batch_size):
        ts = np.random.choice(np.arange(1, self.num_steps+1), batch_size)
        return ts.tolist()

    def get_sigmas(self, t, flexibility):
        assert 0 <= flexibility and flexibility <= 1
        sigmas = self.sigmas_flex[t] * flexibility + self.sigmas_inflex[t] * (1 - flexibility)
        return sigmas

class DiffusionTraj(nn.Module):
    def __init__(self, net, var_sched):
        super().__init__()
        self.net = net                             # TransformerConcatLinear이 net에 들어감
        self.var_sched = var_sched

    def get_loss(self, x_0, context, t=None):    # x_0가 지금 future trajectorydml GT     ## 오 우리는 이거 planning GT넣어주면 된다 아닌가???
                                                 # context는 각종 encoding된 과거 정보들.  ## 우리는 이거 우리만의 encoded_x를 넣어주자. 

        batch_size, _, point_dim = x_0.size()
        if t == None:
            t = self.var_sched.uniform_sample_t(batch_size)

        alpha_bar = self.var_sched.alpha_bars[t]
        beta = self.var_sched.betas[t].cuda()

        c0 = torch.sqrt(alpha_bar).view(-1, 1, 1).cuda()       # (B, 1, 1)
        c1 = torch.sqrt(1 - alpha_bar).view(-1, 1, 1).cuda()   # (B, 1, 1)

        e_rand = torch.randn_like(x_0).cuda()  # (B, N, d)


        e_theta = self.net(c0 * x_0 + c1 * e_rand, beta=beta, context=context)   # self.net (TransformerConcatLinear)에 학습된 diffusion model의 c0와 c1, 그리고 노이즈를 기반으로 경로 생성
        # 논문 3.4 inference 파트 바로 위쪽 보면 loss 식 있음.
        

        loss = F.mse_loss(e_theta.view(-1, point_dim), e_rand.view(-1, point_dim), reduction='mean')
        return loss  # reverse process (y_K -> y_0)를 training 한 것임./ 
    
    def get_log_prob(self, x_0, context, plan_all, forecast, t=None, flexibility=0.0, eta=1.0):
        batch_size = context.size(0)  # encoder의 출력으로부터 받아온 사이즈
        x_T = torch.randn([batch_size, plan_all[0].shape[-2], plan_all[0].shape[-1]]).to(context.device)    #(point_dim은 x,y를 의미하는 거 같음. 그리고 num_point는 얼마나 먼 미래까지 생성할 것인가) 
        traj = {self.var_sched.num_steps: x_T}
        log_probs = {}
        stride = 1
        for t in range(self.var_sched.num_steps, 0, -stride):
            z = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            alpha = self.var_sched.alphas[t]
            alpha_bar = self.var_sched.alpha_bars[t]
            alpha_bar_next = self.var_sched.alpha_bars[t-stride]
            beta_prod_t = 1 - alpha_bar
            beta_prod_t_prev = 1 - alpha_bar_next
            sigma = self.var_sched.get_sigmas(t, flexibility)
            std_dev_t = eta * sigma
            c0 = 1.0 / torch.sqrt(alpha)
            c1 = (1 - alpha) / torch.sqrt(1 - alpha_bar)

            x_t = traj[t]                                       # randn 처음 넣어준게 들어감. 왜 randn이 들어가지????? model에 넣어준 결과가 들어가야 하는거 아닌가??? 
            beta = self.var_sched.betas[[t]*batch_size]
            e_theta = self.net(x_t, beta=beta, context=context)
            
            # ddim sampling
            pred_original_sample = (x_t - e_theta * (1 - alpha_bar).sqrt()) / alpha_bar.sqrt()
            
            x_next = alpha_bar_next.sqrt() * pred_original_sample + (1 - alpha_bar_next).sqrt() * e_theta
            # print("alpha_bar_next: ", alpha_bar_next)
            pred_sample_direction = (1 - alpha_bar_next - std_dev_t**2) ** (0.5) * e_theta
            # 지금 이게 루트 안에 음의 값이 들어가서 nan이 되버림
            
            # x_next = alpha_bar_next.sqrt() * pred_original_sample + (1 - alpha_bar_next).sqrt() * e_theta       
            
            prev_sample_mean = (alpha_bar_next ** (0.5) * pred_original_sample + pred_sample_direction)

            # TODO: 이전 샘플 기반으로 하니깐 잘 안됨?
            prev_sample = prev_sample_mean + std_dev_t * torch.randn([batch_size, plan_all[0].shape[-2], plan_all[0].shape[-1]]).to(context.device)
            # prev_sample = plan_all[t-1].cuda()
            
            log_prob = (
            -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (std_dev_t**2))
            - torch.log(std_dev_t)
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
            )
            log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
            # print("하잉 1 여기 체크중: ", log_prob)
            log_probs[t] = log_prob
            traj[t-stride] = x_next.detach()     # Stop gradient and save trajectory.
            traj[t] = traj[t]         # Move previous output to CPU memory.
            '''
            if (t == 1):
                print("sigma: ", sigma)
                print("alpha_bar_next: ", alpha_bar_next)
                print("std_dev_t**2: ", std_dev_t**2)
                print("1 - alpha_bar_next - std_dev_t**2: ", 1 - alpha_bar_next - std_dev_t**2)
                print("log_prob: ", log_prob)
                print("std_dev_t: ", std_dev_t)
            '''
        return log_probs  # reverse process (y_K -> y_0)를 training 한 것임./ 

    def get_next_denoised_sample(self, num_points, context, point_dim=2, flexibility=0.0, sampling="ddIm", step=1, current_timestep=None, x_t = None):
        # TODO: 아직 맞는지 점검 x임 
        sampling = "ddim"
        batch_size = context.size(0)
        beta_list = []

        for in_batch_each_sample in range(batch_size):
            beta = self.var_sched.betas[current_timestep[in_batch_each_sample]]
            beta_list.append(beta)

        beta_final = torch.stack(beta_list)  # 이거 나중에 원래대로 수정하기 
        e_theta = self.net(x_t, beta=beta_final, context=context)               # NOTE: 128,8,2
        return e_theta                # TODO: 여기 noise_pred가 e_theta와 같은건지 체크한번 ㄱㄱ

    def get_logprob_from_noise_pred(self, model_output, current_timestep, x_t, prev_sample, step=1, flexibility = 0.0, eta = 1.0, forecaster_gradient=None):
        sampling = "ddim"
        # TODO: 여기 해야함 이제
        if sampling == "ddim":
            stride = step
            # print("stride: ", stride)
            # NOTE: 현재 128개의 배치를 들고오는데, 128개 각각 다른 current timestep을 가지고 있음. 128개 모두 긱긱 아래의 계산과정을 거쳐줘야 하므로, 128 사이즈인 애는 128,1,1 사이즈로 바꿔서 배치 내의 샘플별로 연산이 되도록 해주었음. 
            alpha = self.var_sched.alphas[current_timestep].unsqueeze(1).unsqueeze(1)
            alpha_bar = self.var_sched.alpha_bars[current_timestep].unsqueeze(1).unsqueeze(1)
            alpha_bar_next = self.var_sched.alpha_bars[current_timestep-stride].unsqueeze(1).unsqueeze(1)

            sigma = self.var_sched.get_sigmas(current_timestep, flexibility).unsqueeze(1).unsqueeze(1)
            std_dev_t = eta * sigma

            c0 = 1.0 / torch.sqrt(alpha)
            c1 = (1 - alpha) / torch.sqrt(1 - alpha_bar)

            # beta = self.var_sched.betas[[current_timestep]*batch_size]

            e_theta = model_output
            # breakpoint()  # TODO: 지금 여기 수정 중
            # alpha_bar
            x0_t = (x_t - e_theta * (1 - alpha_bar).sqrt()) / alpha_bar.sqrt()   

            pred_sample_direction = (1 - alpha_bar_next - std_dev_t**2) ** (0.5) * e_theta       
            prev_sample_mean = (alpha_bar_next ** (0.5) * x0_t + pred_sample_direction)               # NOTE: x0_t가 ddpo 코드에서 pred_original_sample

            if forecaster_gradient == True: 
                log_prob = (
                -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (std_dev_t**2))
                - torch.log(std_dev_t)
                - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
                )
            else:
                log_prob = (
                -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (std_dev_t**2))
                - torch.log(std_dev_t)
                - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
                )
            log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))

        return log_prob

    def sample_traj_logprob(self, num_points, context, sample, bestof, point_dim=2, flexibility=0.0, eta=1.0, ret_traj=False, sampling="ddpm", step=1, forecast_gradient=None):
        # sampling = "ddim"     # code error 방지를 위해 그냥 바로 ddim으로 지정 
        traj_list = []
        batch_size = context.size(0)  # encoder의 출력으로부터 받아온 사이즈
        if bestof:
            x_T = torch.randn([batch_size, num_points, point_dim]).to(context.device)    #(point_dim은 x,y를 의미하는 거 같음. 그리고 num_point는 얼마나 먼 미래까지 생성할 것인가) 
        else:                                                                            # 지금 여기 12자나? game theoretic planner 에서도 12였음.(plan_horizon=12)
            x_T = torch.zeros([batch_size, num_points, point_dim]).to(context.device)
        traj = {self.var_sched.num_steps: x_T}
        log_probs = {}
        stride = step
        # print("stride: ", stride)
        # stride = int(100/stride)
        
        for t in range(self.var_sched.num_steps, 0, -stride):
            z = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            # print("self.var_sched.num_steps: ", self.var_sched.num_steps)
            # print(t)
            alpha = self.var_sched.alphas[t]
            alpha_bar = self.var_sched.alpha_bars[t]
            alpha_bar_next = self.var_sched.alpha_bars[t-stride]
            sigma = self.var_sched.get_sigmas(t, flexibility)
            std_dev_t = eta * sigma

            c0 = 1.0 / torch.sqrt(alpha)
            c1 = (1 - alpha) / torch.sqrt(1 - alpha_bar)

           
            x_t = traj[t]                                      
            beta = self.var_sched.betas[[t]*batch_size]
            e_theta = self.net(x_t, beta=beta, context=context)
            if sampling == "ddpm":
                x_next = c0 * (x_t - c1 * e_theta) + sigma * z
            elif sampling == "ddim":
                x0_t = (x_t - e_theta * (1 - alpha_bar).sqrt()) / alpha_bar.sqrt()                  # NOTE: pred_original_sample 은 x0_t이다.  e_theta 가 곧 model ouput
                x_next = alpha_bar_next.sqrt() * x0_t + (1 - alpha_bar_next).sqrt() * e_theta

            else:
                raise NotImplementedError(f'sampling method {sampling} is not implented')

            if sampling == "ddim":
                if forecast_gradient == True:
                    with torch.no_grad():
                        pred_sample_direction = (1 - alpha_bar_next - std_dev_t**2) ** (0.5) * e_theta    
                        prev_sample_mean = (alpha_bar_next ** (0.5) * x0_t + pred_sample_direction)
                        # print("prev_sample_mean :", prev_sample_mean.mean())
                        # TODO: 이전 샘플 기반으로 하니깐 잘 안됨?
                        prev_sample = prev_sample_mean + std_dev_t * torch.randn([batch_size, num_points, point_dim]).to(context.device)   
                        # print("prev_sample :", prev_sample.mean())
                        # prev_sample = plan_all[t-1].cuda()
                        # print("prev_sample: ", prev_sample)

                        log_prob = (
                        -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (std_dev_t**2))
                        - torch.log(std_dev_t)
                        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
                        )
                        log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
                        log_probs[t] = log_prob
                else: 
                    # NOTE: 여기도 사실 no grad 이기는 함. 나중에 코드 정리할 때 위랑 통합해서 정리하기 
                    pred_sample_direction = (1 - alpha_bar_next - std_dev_t**2) ** (0.5) * e_theta    
                    prev_sample_mean = (alpha_bar_next ** (0.5) * x0_t + pred_sample_direction)
                    # print("prev_sample_mean :", prev_sample_mean.mean())
                    # TODO: 이전 샘플 기반으로 하니깐 잘 안됨?
                    prev_sample = prev_sample_mean + std_dev_t * torch.randn([batch_size, num_points, point_dim]).to(context.device)   
                    # print("prev_sample :", prev_sample.mean())
                    # prev_sample = plan_all[t-1].cuda()
                    # print("prev_sample: ", prev_sample)

                    log_prob = (
                    -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (std_dev_t**2))
                    - torch.log(std_dev_t)
                    - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
                    )
                    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
                    log_probs[t] = log_prob
            # print(log_prob)

            ##########################################################################################################
            if forecast_gradient == True:
                traj[t-stride] = x_next
            else:
                traj[t-stride] = x_next.detach()     # Stop gradient and save trajectory.
            # traj[t] = traj[t].cpu()         # Move previous output to CPU memory.
            if not ret_traj:
                del traj[t]

        if ret_traj:
            traj_list.append(traj)
        else:
            traj_list.append(traj[0])
        
        # print("log_probs[1]: ",log_probs[1])
        return traj_list, log_probs
    
    def sample_only_one(self, num_points, context, sample, bestof, point_dim=2, flexibility=0.0, ret_traj=False, sampling="ddpm", step=100):
        traj_list = []
        batch_size = context.size(0)  # encoder의 출력으로부터 받아온 사이즈
        torch.manual_seed(2200)
        # breakpoint()
        if bestof:
            x_T = torch.randn([batch_size, num_points, point_dim]).to(context.device)    #(point_dim은 x,y를 의미하는 거 같음. 그리고 num_point는 얼마나 먼 미래까지 생성할 것인가) 
        else:                                                                            # 지금 여기 12자나? game theoretic planner 에서도 12였음.(plan_horizon=12)
            x_T = torch.zeros([batch_size, num_points, point_dim]).to(context.device)
        traj = {self.var_sched.num_steps: x_T}
        stride = step
        # print(f"just smapling_stride and sampling method, stride: {stride}, sampling: {sampling}")
        #stride = int(100/stride)
        for t in range(self.var_sched.num_steps, 0, -stride):
            z = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            alpha = self.var_sched.alphas[t]
            alpha_bar = self.var_sched.alpha_bars[t]
            alpha_bar_next = self.var_sched.alpha_bars[t-stride]
            #pdb.set_trace()
            sigma = self.var_sched.get_sigmas(t, flexibility)

            c0 = 1.0 / torch.sqrt(alpha)
            c1 = (1 - alpha) / torch.sqrt(1 - alpha_bar)

            x_t = traj[t]
            beta = self.var_sched.betas[[t]*batch_size]
            e_theta = self.net(x_t, beta=beta, context=context)
            if sampling == "ddpm":
                x_next = c0 * (x_t - c1 * e_theta) + sigma * z
            elif sampling == "ddim":
                x0_t = (x_t - e_theta * (1 - alpha_bar).sqrt()) / alpha_bar.sqrt()
                x_next = alpha_bar_next.sqrt() * x0_t + (1 - alpha_bar_next).sqrt() * e_theta
            else:
                raise NotImplementedError(f'sampling method {sampling} is not implented')
            traj[t-stride] = x_next.detach()     # Stop gradient and save trajectory.
            # traj[t] = traj[t].cpu()         # Move previous output to CPU memory.
            if not ret_traj:
                del traj[t]

        if ret_traj:
            traj_list.append(traj)
        else:
            traj_list.append(traj[0])
        return traj_list

    def sample(self, num_points, context, sample, bestof, point_dim=2, flexibility=0.0, ret_traj=False, sampling="ddpm", step=100):
        traj_list = []
        for i in range(sample):
            batch_size = context.size(0)
            # torch.manual_seed(0)
            # breakpoint()
            if bestof:
                x_T = torch.randn([batch_size, num_points, point_dim]).to(context.device)
            else:
                x_T = torch.zeros([batch_size, num_points, point_dim]).to(context.device)
            traj = {self.var_sched.num_steps: x_T}
            stride = step
            #stride = int(100/stride)
            for t in range(self.var_sched.num_steps, 0, -stride):
                z = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
                alpha = self.var_sched.alphas[t]
                alpha_bar = self.var_sched.alpha_bars[t]
                alpha_bar_next = self.var_sched.alpha_bars[t-stride]
                #pdb.set_trace()
                sigma = self.var_sched.get_sigmas(t, flexibility)

                c0 = 1.0 / torch.sqrt(alpha)
                c1 = (1 - alpha) / torch.sqrt(1 - alpha_bar)

                x_t = traj[t]
                beta = self.var_sched.betas[[t]*batch_size]
                e_theta = self.net(x_t, beta=beta, context=context)
                if sampling == "ddpm":
                    x_next = c0 * (x_t - c1 * e_theta) + sigma * z
                elif sampling == "ddim":
                    x0_t = (x_t - e_theta * (1 - alpha_bar).sqrt()) / alpha_bar.sqrt()
                    x_next = alpha_bar_next.sqrt() * x0_t + (1 - alpha_bar_next).sqrt() * e_theta
                else:
                    raise NotImplementedError(f'sampling method {sampling} is not implented')
                traj[t-stride] = x_next.detach()     # Stop gradient and save trajectory.
                traj[t] = traj[t].cpu()         # Move previous output to CPU memory.
                if not ret_traj:
                   del traj[t]

            if ret_traj:
                traj_list.append(traj)
            else:
                traj_list.append(traj[0])
        return torch.stack(traj_list)


    def sample_ddpo(self, num_points, context, sample, bestof, prev_sample=None, point_dim=2, flexibility=0.0, ret_traj=False, step=100, eta=1.0):
        traj_list, log_prob_list = [], []
        for i in range(sample):
            batch_size = context.size(0)  # encoder의 출력으로부터 받아온 사이즈
            if bestof:
                x_T = torch.randn([batch_size, num_points, point_dim]).to(context.device)    #(point_dim은 x,y를 의미하는 거 같음. 그리고 num_point는 얼마나 먼 미래까지 생성할 것인가) 
            else:                                                                            # 지금 여기 12자나? game theoretic planner 에서도 12였음.(plan_horizon=12)
                x_T = torch.zeros([batch_size, num_points, point_dim]).to(context.device)
            traj = {self.var_sched.num_steps: x_T}
            stride = step
            #stride = int(100/stride)
            for t in range(self.var_sched.num_steps, 0, -stride):
                z = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
                alpha = self.var_sched.alphas[t]
                alpha_bar = self.var_sched.alpha_bars[t]                    # alpha_bar가 곧 alpha_prod_t 
                alpha_bar_next = self.var_sched.alpha_bars[t-stride]        # alpha_bar_next가 곧 alpha_prod_t_prev
                std_dev_t = eta * sigma ** (0.5)
                #pdb.set_trace()
                sigma = self.var_sched.get_sigmas(t, flexibility)

                c0 = 1.0 / torch.sqrt(alpha)
                c1 = (1 - alpha) / torch.sqrt(1 - alpha_bar)

                x_t = traj[t]                                           # x_t가 곧 sample
                beta = self.var_sched.betas[[t]*batch_size]           
                e_theta = self.net(x_t, beta=beta, context=context)   # e_theta가 곧 model_output
                
                x0_t = (x_t - e_theta * (1 - alpha_bar).sqrt()) / alpha_bar.sqrt()
                x_next = alpha_bar_next.sqrt() * x0_t + (1 - alpha_bar_next).sqrt() * e_theta
                
                # ddim sampling
                pred_original_sample = (x_t - e_theta * (1 - alpha_bar).sqrt()) / alpha_bar.sqrt()                              # pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)
                pred_epsilon = (x_t - alpha_bar**(0.5) * pred_original_sample) / (1 - alpha_bar)**(0.5)    
                # pred_epsilon = (sample - alpha_prod_t ** (0.5) * pred_original_sample) / beta_prod_t ** (0.5)
                pred_sample_direction = (1 - alpha_bar_next - std_dev_t**2) ** (0.5) * pred_epsilon                                             # pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2) ** (0.5) * pred_epsilon  
                # 여기 위에 수식대로 변형해보자 
                # x_next = alpha_bar_next.sqrt() * pred_original_sample + (1 - alpha_bar_next).sqrt() * e_theta       
                
                prev_sample_mean = (alpha_bar_next ** (0.5) * pred_original_sample + pred_sample_direction)
                if prev_sample == None:
                    variance_noise = randn_tensor(e_theta.shape, device=e_theta.device, dtype=e_theta.dtype)
                    prev_sample = prev_sample_mean + std_dev_t * variance_noise
                log_prob = (
                -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (std_dev_t**2))
                - torch.log(std_dev_t)
                - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
                )
                log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
                # 모든 timestep 에 대해 L2 & collision reward?
                traj[t-stride] = x_next.detach()     # Stop gradient and save trajectory.
                traj[t] = traj[t].cpu()         # Move previous output to CPU memory.
                if not ret_traj:
                   del traj[t]

            if ret_traj:
                traj_list.append(traj)
            else:
                traj_list.append(traj[0])
        return torch.stack(traj_list)