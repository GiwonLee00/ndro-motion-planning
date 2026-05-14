from methods.original_ddpo import original_ddpo_trainer
# from methods.original_ddpo_plusadv import original_ddpo_plusadv_trainer
# from methods.original_ddpo_reward_nonormalize import original_ddpo_rewardnonorm_trainer

def method_factory(method_name: str):
    try:
        Trainer = eval(method_name)
    except:
        raise KeyError(f'trainer method {method_name} is not available')

    return Trainer