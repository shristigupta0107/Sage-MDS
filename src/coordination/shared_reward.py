from src.reinforcement_learning.reward_function import shared_reward
class SharedReward:
    def __call__(self,**metrics): return shared_reward(**metrics)
