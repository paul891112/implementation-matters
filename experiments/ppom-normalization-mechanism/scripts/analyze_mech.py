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
