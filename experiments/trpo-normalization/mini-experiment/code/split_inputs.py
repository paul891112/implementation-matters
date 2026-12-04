"""Route two views of each observation without changing networks or optimizers."""
import numpy as np
from policy_gradients.custom_env import Env
from policy_gradients.models import CtsPolicy, ValueDenseNet


class SplitFilter:
    def __init__(self, original, actor_norm, critic_norm):
        self.original = original
        self.actor_norm = actor_norm
        self.critic_norm = critic_norm

    def reset(self):
        self.original.reset()

    def __call__(self, observation, **kwargs):
        raw = np.asarray(observation).copy()
        # Exactly one running-statistics update per observation, as released.
        normalized = self.original(observation, **kwargs)
        actor = normalized if self.actor_norm else raw
        critic = normalized if self.critic_norm else raw
        return np.concatenate((actor, critic))


class SplitEnv(Env):
    def __init__(self, game, norm_states, norm_rewards, params,
                 add_t_with_horizon=None, clip_obs=None, clip_rew=None):
        assert add_t_with_horizon is None
        a, c = params.ACTOR_NORM_STATES, params.CRITIC_NORM_STATES
        assert norm_states == (a or c)
        super().__init__(game, a or c, norm_rewards, params,
                         add_t_with_horizon, clip_obs, clip_rew)
        self.raw_num_features = self.num_features
        self.state_filter = SplitFilter(self.state_filter, a, c)
        self.num_features *= 2  # Transport only; each network still receives N features.


class SplitPolicy(CtsPolicy):
    def __init__(self, state_dim, action_dim, init, time_in_state=False):
        assert not time_in_state and state_dim % 2 == 0
        self.view_size = state_dim // 2
        super().__init__(self.view_size, action_dim, init, time_in_state=False)

    def forward(self, x):
        assert x.shape[-1] == 2 * self.view_size
        return super().forward(x[..., :self.view_size].contiguous())


class SplitValue(ValueDenseNet):
    def __init__(self, state_dim, init):
        assert state_dim % 2 == 0
        self.view_size = state_dim // 2
        super().__init__(self.view_size, init)

    def forward(self, x):
        assert x.shape[-1] == 2 * self.view_size
        return super().forward(x[..., self.view_size:].contiguous())


def install():
    import policy_gradients.agent as agent
    agent.Env = SplitEnv
    def policy(name):
        assert name == 'CtsPolicy'
        return SplitPolicy
    def value(name):
        assert name == 'ValueNet'
        return SplitValue
    agent.policy_net_with_name = policy
    agent.value_net_with_name = value
