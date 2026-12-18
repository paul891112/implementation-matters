"""Group 47 mechanism experiments: opt-in code changes for the authors' PPO code.
Every change is OFF by default, so existing configs behave exactly as before.
  kl_early_stop  (float, default -1): stop PPO epochs once mean KL(old||new) > target   [experiment D]
  value_obs_norm (bool,  default False): running obs normalization inside the value net only [experiment E]
Usage: python patch_code.py /path/to/implementation-matters/src
"""
import sys, os, shutil
SRC = sys.argv[1]
def patch(rel, old, new, marker):
    p = os.path.join(SRC, rel); s = open(p).read()
    if marker in s:
        print(f'  {rel}: already patched ({marker})'); return
    assert s.count(old) == 1, f'{rel}: anchor not found exactly once:\n{old}'
    if not os.path.exists(p + '.orig'): shutil.copy(p, p + '.orig')
    open(p, 'w').write(s.replace(old, new)); print(f'  {rel}: patched ({marker})')

# ---- D: KL early stopping in ppo_step ----
patch('policy_gradients/steps.py',
"""    for _ in range(params.PPO_EPOCHS):
        state_indices = np.arange(all_states.shape[0])""",
"""    # [G47 KL_EARLY_STOP] stop the epoch loop once mean KL(old || new) exceeds the target
    kl_target = getattr(params, 'KL_EARLY_STOP', -1)
    if kl_target > 0:
        with ch.no_grad():
            old_pds_es = net(all_states)
    params.LAST_PPO_EPOCHS, params.LAST_PPO_KL = params.PPO_EPOCHS, -1.0
    for epoch_i in range(params.PPO_EPOCHS):
        if kl_target > 0 and epoch_i > 0:
            with ch.no_grad():
                kl_now = net.calc_kl(old_pds_es, net(all_states)).mean().item()
            params.LAST_PPO_KL = kl_now
            if kl_now > kl_target:
                params.LAST_PPO_EPOCHS = epoch_i
                break
        state_indices = np.arange(all_states.shape[0])""", 'G47 KL_EARLY_STOP')

# ---- E: value-network-only observation normalization ----
patch('policy_gradients/models.py',
"""ACTIVATION = nn.Tanh""",
"""ACTIVATION = nn.Tanh

class NormalizedValue(nn.Module):
    '''[G47 VALUE_OBS_NORM] Running mean/std normalization applied only to the
    value network's input. Statistics are updated once per rollout batch
    (parallel Welford merge), with the same 1e-8 epsilon and optional clip as ZFilter.'''
    def __init__(self, net, num_features, clip=None):
        super().__init__()
        self.net, self.clip = net, (clip if clip and clip > 0 else None)
        self.register_buffer('mean', ch.zeros(num_features))
        self.register_buffer('m2', ch.zeros(num_features))
        self.register_buffer('count', ch.zeros(()))
    def update(self, states):
        x = states.detach().reshape(-1, states.shape[-1]).double()
        n_b = x.shape[0]; mean_b = x.mean(0); m2_b = ((x - mean_b) ** 2).sum(0)
        n_a = self.count.double(); delta = mean_b - self.mean.double(); tot = n_a + n_b
        self.mean.copy_((self.mean.double() + delta * n_b / tot).float())
        self.m2.copy_((self.m2.double() + m2_b + delta ** 2 * n_a * n_b / tot).float())
        self.count.copy_(tot.float())
    def forward(self, x):
        std = (self.m2 / (self.count - 1).clamp(min=1)).sqrt()
        x = (x - self.mean) / (std + 1e-8)
        if self.clip:
            x = x.clamp(-self.clip, self.clip)
        return self.net(x)""", 'G47 VALUE_OBS_NORM')

patch('policy_gradients/agent.py',
"""        self.val_model = value_net_class(self.NUM_FEATURES, self.INITIALIZATION)
        self.val_opt""",
"""        self.val_model = value_net_class(self.NUM_FEATURES, self.INITIALIZATION)
        if getattr(self.params, 'VALUE_OBS_NORM', False):  # [G47 VALUE_OBS_NORM]
            assert not self.NORM_STATES and not self.SHARE_WEIGHTS, 'value_obs_norm needs norm_states=False'
            self.val_model = NormalizedValue(self.val_model, self.NUM_FEATURES, self.CLIP_OBSERVATIONS)
        self.val_opt""", 'G47 VALUE_OBS_NORM')

patch('policy_gradients/agent.py',
"""            if not self.SHARE_WEIGHTS:
                values = self.val_model(trajs.states).squeeze(-1)""",
"""            if getattr(self.params, 'VALUE_OBS_NORM', False):  # [G47 VALUE_OBS_NORM update]
                self.val_model.update(trajs.states)
            if not self.SHARE_WEIGHTS:
                values = self.val_model(trajs.states).squeeze(-1)""", 'G47 VALUE_OBS_NORM update')

# ---- logging of early stopping (epochs used, KL at stop) ----
patch('policy_gradients/agent.py',
"""        if self.advanced_logging:
            paper_constraint_cols""",
"""        if getattr(self.params, 'KL_EARLY_STOP', -1) > 0:  # [G47 KL_EARLY_STOP log]
            self.store.add_table('early_stop', {'epochs_used': int, 'kl_last_check': float})

        if self.advanced_logging:
            paper_constraint_cols""", 'G47 KL_EARLY_STOP log')

patch('policy_gradients/agent.py',
"""        self.store['optimization'].flush_row()
        # End logging code""",
"""        self.store['optimization'].flush_row()
        if getattr(self.params, 'KL_EARLY_STOP', -1) > 0 and self.MODE == 'ppo':  # [G47 KL_EARLY_STOP flush]
            self.store.log_table_and_tb('early_stop', {'epochs_used': int(self.params.LAST_PPO_EPOCHS),
                                                       'kl_last_check': float(self.params.LAST_PPO_KL)})
            self.store['early_stop'].flush_row()
        # End logging code""", 'G47 KL_EARLY_STOP flush')
print('done')
