"""Round 2 configs (all PPO-M with norm_states=False plus ONE change). Run inside configs/.
  H: policy-only obs normalization (Humanoid, Walker2d), 10 runs each
  K: value-only obs normalization  (Humanoid, Walker2d), 5 runs each  -> completes the 2x2 with E
  J: 5 extra plain-OFF Walker2d runs, written into results/mech_C_walker_off (C_walker had only 5)
Usage: python make_configs2.py [--smoke]
"""
import re, sys
SMOKE = '--smoke' in sys.argv
EXPS = {
  'H_humanoid_polnorm': ('humanoid_ppom.py', 9e-5, 10, {'policy_obs_norm': [True]}, None),
  'H_walker_polnorm':   ('walker_ppom.py',   1e-4, 10, {'policy_obs_norm': [True]}, None),
  'K_humanoid_valnorm': ('humanoid_ppom.py', 9e-5, 5,  {'value_obs_norm': [True]},  None),
  'K_walker_valnorm':   ('walker_ppom.py',   1e-4, 5,  {'value_obs_norm': [True]},  None),
  'J_walker_off':       ('walker_ppom.py',   1e-4, 5,  {},                          'mech_C_walker_off'),
}
for name, (base, lr, n, extra, outname) in EXPS.items():
    s = open(base).read()
    tag = ('smoke_' if SMOKE else 'mech_') + name
    outdir = ('smoke_' + name) if SMOKE else (outname or tag)
    if SMOKE: n = 1
    s, n1 = re.subn(r'"out_dir": \["[^"]*"\]', f'"out_dir": ["results/{outdir}/agents"]', s)
    s, n2 = re.subn(r'"ppo_lr_adam": \[[^\]]*\] \* \d+,', f'"ppo_lr_adam": [{lr!r}] * {n},', s)
    s, n3 = re.subn(r'"save_iters": \[\d+\]', '"save_iters": [0]', s)
    add = {'norm_states': [False], **extra}
    if SMOKE: add['train_steps'] = [3]
    add_txt = ''.join(f'    "{k}": {v!r},\n' for k, v in add.items())
    s, n4 = re.subn(r'(    "cpu": \[True\],\n)', r'\1' + add_txt, s)
    assert (n1, n2, n3, n4) == (1, 1, 1, 1), (name, n1, n2, n3, n4)
    open(f'{tag}.py', 'w').write(s)
    print(f'{tag}.py: {n} runs -> results/{outdir}/agents  extra={add}')
