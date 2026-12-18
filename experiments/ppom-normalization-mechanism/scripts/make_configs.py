"""Generate the mechanism-experiment configs from the authors' PPO-M configs.
All arms use PPO-M with norm_states=False (the 'OFF' condition) plus ONE change.
Usage (inside implementation-matters/configs):  python make_configs.py [--smoke]
"""
import re, sys
SMOKE = '--smoke' in sys.argv
EXPS = {
  # name: (base config, out_dir tag, list of lr values (one per run), extra params)
  'D_humanoid_klstop': ('humanoid_ppom.py', [9e-5] * 5,  {'kl_early_stop': [0.03, 0.04]}),
  'E_hopper_valnorm':  ('hopper_ppom.py',   [1.7e-4] * 10, {'value_obs_norm': [True]}),
  'F_walker_lr':       ('walker_ppom.py',   [5e-5] * 5 + [2e-4] * 5 + [4e-4] * 5, {}),
  'G_humanoid_lr':     ('humanoid_ppom.py', [2.25e-5] * 5 + [4.5e-5] * 5, {}),
  # Same-machine controls: plain OFF (no fix). Needed if this machine/engine differs from the baseline runs.
  'C_hopper_off':      ('hopper_ppom.py',   [1.7e-4] * 5, {}),
  'C_walker_off':      ('walker_ppom.py',   [1e-4] * 5,   {}),
  'C_humanoid_off':    ('humanoid_ppom.py', [9e-5] * 5,   {}),
}
for name, (base, lrs, extra) in EXPS.items():
    s = open(base).read()
    tag = ('smoke_' if SMOKE else 'mech_') + name
    if SMOKE:
        lrs = sorted(set(lrs))[:1]
    s, n1 = re.subn(r'"out_dir": \["[^"]*"\]', f'"out_dir": ["results/{tag}/agents"]', s)
    s, n2 = re.subn(r'"ppo_lr_adam": \[[^\]]*\] \* \d+,', f'"ppo_lr_adam": {lrs!r},', s)
    s, n3 = re.subn(r'"save_iters": \[\d+\]', '"save_iters": [0]', s)
    add = {'norm_states': [False], **extra}
    if SMOKE:
        add['train_steps'] = [3]
        add = {k: (v[:1] if isinstance(v, list) else v) for k, v in add.items()}
    add_txt = ''.join(f'    "{k}": {v!r},\n' for k, v in add.items())
    s, n4 = re.subn(r'(    "cpu": \[True\],\n)', r'\1' + add_txt.replace('\\', '\\\\'), s)
    assert (n1, n2, n3, n4) == (1, 1, 1, 1), (name, n1, n2, n3, n4)
    out = f'{tag}.py'; open(out, 'w').write(s)
    n_runs = len(lrs) * max([len(v) for v in add.values()] + [1])
    print(f'{out}: {n_runs} runs -> results/{tag}/agents  extra={add}')
