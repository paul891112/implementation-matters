#!/bin/bash
# Group 47 - round 2 of the mechanism experiments: policy-only / value-only observation normalization.
# Requires setup_mech.sh to have been run first. Upload to /home/renku/work, then: bash /home/renku/work/setup_mech2.sh
set -e
REPO=/home/renku/work/implementation-matters
source /home/renku/work/opt/activate.sh
cd "$REPO/configs"
grep -q "G47 VALUE_OBS_NORM" "$REPO/src/policy_gradients/models.py" || { echo "Run setup_mech.sh first"; exit 1; }

cat > patch_code2.py <<'G47_EOF'
"""Group 47, round 2: policy-network-only observation normalization (opt-in, default OFF).
  policy_obs_norm (bool, default False): running mean/std normalization of the POLICY input only.
Statistics are frozen during each iteration (rollout + policy update use the same normalizer,
so the PPO ratio starts at exactly 1) and updated with the new batch after the update.
Before the first update the normalizer is the identity.
Usage: python patch_code2.py /path/to/implementation-matters/src   (after patch_code.py)
"""
import sys, os, shutil
SRC = sys.argv[1]
def patch(rel, old, new, marker):
    p = os.path.join(SRC, rel); s = open(p).read()
    if marker in s:
        print(f'  {rel}: already patched ({marker})'); return
    assert s.count(old) == 1, f'{rel}: anchor not found exactly once:\n{old}'
    if not os.path.exists(p + '.orig2'): shutil.copy(p, p + '.orig2')
    open(p, 'w').write(s.replace(old, new)); print(f'  {rel}: patched ({marker})')

patch('policy_gradients/models.py',
"""class NormalizedValue(nn.Module):""",
"""class RunningNorm(nn.Module):
    '''[G47 POLICY_OBS_NORM] Running mean/std normalizer (identity until the first update).'''
    def __init__(self, num_features, clip=None):
        super().__init__()
        self.clip = clip if clip and clip > 0 else None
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
        if self.count < 2:
            return x
        std = (self.m2 / (self.count - 1)).sqrt()
        x = (x - self.mean) / (std + 1e-8)
        return x.clamp(-self.clip, self.clip) if self.clip else x

class NormalizedValue(nn.Module):""", 'G47 POLICY_OBS_NORM')

patch('policy_gradients/agent.py',
"""        self.val_opt = optim.Adam(self.val_model.parameters(), lr=self.VAL_LR, eps=1e-5) """,
"""        self.val_opt = optim.Adam(self.val_model.parameters(), lr=self.VAL_LR, eps=1e-5) 
        if getattr(self.params, 'POLICY_OBS_NORM', False):  # [G47 POLICY_OBS_NORM init]
            assert not self.NORM_STATES and not self.SHARE_WEIGHTS, 'policy_obs_norm needs norm_states=False'
            pm = self.policy_model
            pm.obs_norm = RunningNorm(self.NUM_FEATURES, self.CLIP_OBSERVATIONS)  # buffers only, no parameters
            _orig_forward = pm.forward
            pm.forward = lambda x, *a, **k: _orig_forward(pm.obs_norm(x), *a, **k)""", 'G47 POLICY_OBS_NORM init')

patch('policy_gradients/agent.py',
"""        surr_loss, val_loss = self.take_steps(saps)""",
"""        surr_loss, val_loss = self.take_steps(saps)
        if getattr(self.params, 'POLICY_OBS_NORM', False):  # [G47 POLICY_OBS_NORM update]
            self.policy_model.obs_norm.update(saps.states)""", 'G47 POLICY_OBS_NORM update')
print('done')
G47_EOF

cat > make_configs2.py <<'G47_EOF'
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
G47_EOF

cat > analyze_mech.py <<'G47_EOF'
"""Analyze the mechanism experiments (run on Renku, in configs/, after `source activate.sh`).
Compares each arm with the PPO-M baselines (norm ON = A, norm OFF = B) and reports the
recovery fraction (arm - B) / (A - B), with a bootstrap 95% CI over runs of all three groups.
Usage: python analyze_mech.py baseline_per_run.csv
"""
import sys, glob, os, numpy as np, pandas as pd
from cox.readers import CollectionReader
base = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'baseline_per_run.csv')
rng = np.random.default_rng(0)
rows = []
_c_cache = {}
def c_scores(env):
    '''Same-machine plain-OFF control scores (results/mech_C_<env>_off), or None.'''
    if env not in _c_cache:
        d = f'results/mech_C_{env}_off/agents'
        if os.path.isdir(d):
            f = CollectionReader(d).df('final_results'); _c_cache[env] = f[f['iteration'] == 487]['5_rewards'].values
        else:
            _c_cache[env] = None
    return _c_cache[env]
for d in sorted(glob.glob('results/mech_*/agents')):
    exp = d.split('/')[1].replace('mech_', ''); env = next(e for e in ['humanoid', 'hopper', 'walker'] if e in exp)
    r = CollectionReader(d)
    meta = r.df('metadata'); fin = r.df('final_results')
    kl = r.df('paper_constraints_train').groupby('exp_id')['avg_kl'].mean().rename('mean_kl')
    df = meta.merge(fin[['exp_id', '5_rewards', 'iteration']], on='exp_id').merge(kl, left_on='exp_id', right_index=True, how='left')
    try:
        es = r.df('early_stop').groupby('exp_id')['epochs_used'].mean().rename('epochs_used')
        df = df.merge(es, left_on='exp_id', right_index=True, how='left')
    except Exception:
        df['epochs_used'] = 10.0
    df = df[df['iteration'] == 487]          # complete runs only
    keys = ['ppo_lr_adam'] + [k for k in ['kl_early_stop', 'value_obs_norm'] if k in df.columns]
    A = base[(base.env == env) & (base.condition == 'on')]
    B = base[(base.env == env) & (base.condition == 'off')]
    for k, g in df.groupby(keys):
        x = g['5_rewards'].values; a = A.final_score.values; b = B.final_score.values
        rec = (x.mean() - b.mean()) / (a.mean() - b.mean())
        boots = []
        for _ in range(2000):
            xs, as_, bs = rng.choice(x, len(x)), rng.choice(a, len(a)), rng.choice(b, len(b))
            boots.append((xs.mean() - bs.mean()) / (as_.mean() - bs.mean()))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        sb = [rng.choice(x, len(x)).mean() for _ in range(1000)]
        c = c_scores(env); rec_c = rec_c_ci = ''
        if c is not None and not exp.startswith('C_'):
            rec_c = f'{(x.mean() - c.mean()) / (a.mean() - c.mean()):+.0%}'
            bc = [(rng.choice(x, len(x)).mean() - (cs := rng.choice(c, len(c))).mean()) / (rng.choice(a, len(a)).mean() - cs.mean()) for _ in range(2000)]
            rec_c_ci = f'[{np.percentile(bc, 2.5):+.0%}, {np.percentile(bc, 97.5):+.0%}]'
        rows.append(dict(experiment=exp, env=env, setting=dict(zip(keys, k if isinstance(k, tuple) else (k,))), n=len(x),
                         score=round(x.mean()), score_ci=f'[{np.percentile(sb,2.5):.0f}, {np.percentile(sb,97.5):.0f}]',
                         ON=round(a.mean()), OFF=round(b.mean()), recovery=f'{rec:+.0%}', recovery_ci=f'[{lo:+.0%}, {hi:+.0%}]', C_off=(round(c.mean()) if c is not None else ''), rec_vs_C=rec_c, rec_vs_C_ci=rec_c_ci,
                         mean_kl=round(g['mean_kl'].mean(), 4), kl_ON=round(A.mean_kl_train.mean(), 4), kl_OFF=round(B.mean_kl_train.mean(), 4),
                         epochs_used=round(g['epochs_used'].mean(), 2)))
out = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(out.to_string(index=False)); out.to_csv('mechanism_results.csv', index=False)
print('\nsaved mechanism_results.csv  (recovery: 0% = no better than OFF, 100% = as good as ON)')
print('rec_vs_C uses the same-machine control (C_<env>_off) as the OFF reference; use it where C differs from the baseline OFF (Hopper, possibly Walker2d).')
print('Check the C_*_off rows first: their recovery should be near 0%. If not, this machine differs from the baseline runs; then compare arms against the C rows instead of OFF.')
G47_EOF

echo "== applying round-2 code change (policy_obs_norm, default OFF)"
python patch_code2.py "$REPO/src"
python -m py_compile "$REPO/src/policy_gradients/agent.py" "$REPO/src/policy_gradients/models.py"
grep -q PYTHONUNBUFFERED /home/renku/work/opt/activate.sh || echo 'export PYTHONUNBUFFERED=1' >> /home/renku/work/opt/activate.sh
echo "== generating configs"
python make_configs2.py
python make_configs2.py --smoke
echo
echo "Setup done. Next steps (in $REPO/configs):"
echo "  1) smoke test:  bash run_mech.sh --smoke H K J"
echo "  2) real runs:   nohup bash run_mech.sh H K J > logs/mech_master_4.log 2>&1 &"
echo "  3) analysis:    python analyze_mech.py baseline_per_run.csv"
