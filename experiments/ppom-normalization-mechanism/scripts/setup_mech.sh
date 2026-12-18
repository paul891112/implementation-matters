#!/bin/bash
# Group 47 - mechanism experiments for "why does PPO-M get worse without observation normalization?"
# Upload this file to /home/renku/work in your Renku session, then:   bash /home/renku/work/setup_mech.sh
set -e
REPO=/home/renku/work/implementation-matters
[ -d "$REPO/configs" ] || { echo "Cannot find $REPO - clone the authors' code first"; exit 1; }
source /home/renku/work/opt/activate.sh
cd "$REPO/configs"


cat > patch_code.py <<'G47_EOF'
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
G47_EOF

cat > make_configs.py <<'G47_EOF'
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
G47_EOF

cat > run_mech.sh <<'G47_EOF'
#!/bin/bash
# Usage:  bash run_mech.sh --smoke D E F G     (3 iterations, 1 run each, errors shown directly)
#         nohup bash run_mech.sh D > logs/mech_master.log 2>&1 &     (real runs; one or more of D E F G)
source /home/renku/work/opt/activate.sh
export PYTHONPATH=/home/renku/work/implementation-matters/src:/home/renku/work/implementation-matters/src/cox
cd /home/renku/work/implementation-matters/configs
SMOKE=0; if [ "$1" = "--smoke" ]; then SMOKE=1; shift; fi
mkdir -p logs
for e in "$@"; do
 if [ $SMOKE = 1 ]; then FILES=$(ls smoke_${e}_*.py); else FILES=$(ls mech_${e}_*.py); fi
 for f in $FILES; do
  echo "== $(date) start $f"
  rm -rf agent_configs agents
  python $f
  echo "   configs generated: $(ls agent_configs | wc -l)"
  if [ $SMOKE = 1 ]; then
    # run in this process (no worker pool) so any error is printed and stops the script
    python -c "import json, glob; from run import main; [main(json.load(open(c))) for c in sorted(glob.glob('agent_configs/*.json'))]" || { echo "!! SMOKE FAILED: $f"; exit 1; }
  else
    python ../run_agents.py agent_configs > logs/${f%.py}.log 2>&1
  fi
  echo "== $(date) done $f"
 done
done
echo "== ALL DONE"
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
        rows.append(dict(experiment=exp, env=env, setting=dict(zip(keys, k if isinstance(k, tuple) else (k,))), n=len(x),
                         score=round(x.mean()), score_ci=f'[{np.percentile(sb,2.5):.0f}, {np.percentile(sb,97.5):.0f}]',
                         ON=round(a.mean()), OFF=round(b.mean()), recovery=f'{rec:+.0%}', recovery_ci=f'[{lo:+.0%}, {hi:+.0%}]',
                         mean_kl=round(g['mean_kl'].mean(), 4), kl_ON=round(A.mean_kl_train.mean(), 4), kl_OFF=round(B.mean_kl_train.mean(), 4),
                         epochs_used=round(g['epochs_used'].mean(), 2)))
out = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(out.to_string(index=False)); out.to_csv('mechanism_results.csv', index=False)
print('\nsaved mechanism_results.csv  (recovery: 0% = no better than OFF, 100% = as good as ON)')
print('Check the C_*_off rows first: their recovery should be near 0%. If not, this machine differs from the baseline runs; then compare arms against the C rows instead of OFF.')
G47_EOF

cat > measure_saturation.py <<'G47_EOF'
"""Experiment B (no training): input scale of raw MuJoCo observations and how many
first-layer tanh units would be saturated (|pre-activation| > 2) with xavier init,
for raw vs normalized inputs. Run on Renku after `source /home/renku/work/opt/activate.sh`."""
import gym, numpy as np, torch
torch.manual_seed(0); np.random.seed(0)
print(f'{"env":12s} {"dims":>4s} {"std min":>8s} {"std med":>8s} {"std max":>8s} {"max|x|":>8s} {"sat raw":>8s} {"sat norm":>8s}')
for name in ['Walker2d-v2', 'Hopper-v2', 'Humanoid-v2']:
    env = gym.make(name); env.seed(0); obs = [env.reset()]
    for _ in range(5000):
        o, r, d, _ = env.step(env.action_space.sample()); obs.append(o)
        if d: obs.append(env.reset())
    X = np.array(obs, dtype=np.float32); sd = X.std(0)
    W = torch.empty(64, X.shape[1]); torch.nn.init.xavier_uniform_(W)
    raw = torch.from_numpy(X) @ W.T
    norm = torch.from_numpy((X - X.mean(0)) / (sd + 1e-8)) @ W.T
    const = int((sd < 1e-6).sum())
    print(f'{name:12s} {X.shape[1]:4d} {sd[sd>1e-6].min():8.3g} {np.median(sd):8.3g} {sd.max():8.3g} {np.abs(X).max():8.3g} '
          f'{(raw.abs()>2).float().mean().item():8.1%} {(norm.abs()>2).float().mean().item():8.1%}   (constant dims: {const})')
G47_EOF

cat > baseline_per_run.csv <<'G47_EOF'
env,condition,run,final_score,auc,mean_kl_train,median_max_ratio_train,policy_std_end
walker,on,0,3223.494,1705.978,0.014763,1.8887,0.5891
walker,on,1,2100.504,1235.669,0.013649,1.8569,0.5332
walker,on,2,3294.361,1634.306,0.01403,1.9182,0.591
walker,on,3,3630.506,1721.085,0.013697,1.9238,0.5102
walker,on,4,2746.667,1728.301,0.013339,1.8132,0.659
walker,on,5,2796.129,1558.916,0.013614,1.8786,0.5814
walker,on,6,3592.263,1605.474,0.013411,1.8834,0.5632
walker,on,7,2323.693,1714.455,0.014428,2.0031,0.6124
walker,on,8,887.459,663.147,0.014747,1.9859,0.4762
walker,on,9,1917.926,1810.103,0.013717,1.962,0.6111
walker,on,10,2123.52,1230.647,0.014187,1.9255,0.4954
walker,on,11,3172.541,1829.709,0.015044,1.92,0.5332
walker,on,12,2144.613,1023.657,0.014349,1.9249,0.4869
walker,on,13,2948.498,2097.731,0.015073,1.9246,0.6291
walker,on,14,3894.699,1411.322,0.01399,1.862,0.5768
walker,on,15,1688.035,1172.614,0.013975,1.9086,0.5082
walker,on,16,4081.965,2003.16,0.013989,1.9233,0.5947
walker,on,17,3174.509,1575.146,0.0141,1.9652,0.5552
walker,on,18,2156.48,1562.518,0.014556,1.9658,0.5711
walker,on,19,1489.426,1087.474,0.013725,1.9702,0.4971
walker,on,20,2350.927,1628.253,0.014194,1.9343,0.5728
walker,on,21,2583.48,1386.388,0.014794,1.974,0.5803
walker,on,22,1990.157,1417.012,0.014159,1.9643,0.5109
walker,on,23,1357.156,840.571,0.013623,1.9826,0.5571
walker,on,24,3613.093,1469.616,0.014639,1.926,0.5617
walker,on,25,2684.091,1086.11,0.014018,1.8971,0.5575
walker,on,26,2122.294,1021.209,0.01406,1.8686,0.5186
walker,on,27,2782.562,1739.664,0.014502,1.9489,0.6177
walker,on,28,3950.072,2375.145,0.014767,1.976,0.6091
walker,on,29,2633.256,1190.123,0.013528,1.9439,0.5356
walker,on,30,3465.663,1999.743,0.01452,1.9671,0.5934
walker,on,31,2860.59,1652.789,0.014646,2.0387,0.5661
walker,on,32,2026.861,1110.173,0.013821,1.8887,0.5548
walker,on,33,2764.323,1445.892,0.014657,1.9819,0.5696
walker,on,34,2651.157,1113.616,0.013653,1.9111,0.5182
walker,on,35,2576.149,1613.344,0.013972,1.9557,0.5929
walker,on,36,3434.789,1760.949,0.014166,1.9084,0.5612
walker,on,37,2918.491,1810.985,0.014351,1.8859,0.6127
walker,on,38,2303.524,1589.676,0.014125,1.9395,0.5629
walker,on,39,2775.716,1436.743,0.014771,1.937,0.5264
walker,off,0,1046.364,489.617,0.014419,1.9965,0.4772
walker,off,1,674.999,488.891,0.013668,1.9316,0.4597
walker,off,2,1320.004,828.065,0.013388,1.9682,0.4502
walker,off,3,2013.143,879.161,0.01434,1.9763,0.5034
walker,off,4,2379.431,821.828,0.013501,1.9482,0.5313
walker,off,5,1516.214,809.337,0.014083,1.9402,0.4801
walker,off,6,1717.008,993.696,0.013999,1.9497,0.4991
walker,off,7,1777.844,748.135,0.014379,1.9229,0.4852
walker,off,8,2118.85,1385.202,0.014131,1.9206,0.5452
walker,off,9,464.851,362.173,0.013214,1.9178,0.5072
walker,off,10,1413.961,772.791,0.013722,1.927,0.5065
walker,off,11,1462.493,827.615,0.013554,1.9726,0.495
walker,off,12,1879.127,857.121,0.013843,1.9199,0.4937
walker,off,13,820.755,566.934,0.01399,1.9716,0.5018
walker,off,14,1982.209,887.9,0.013143,2.0159,0.5102
walker,off,15,1828.307,1157.646,0.013685,1.881,0.5358
walker,off,16,1077.755,557.976,0.014424,2.0783,0.5013
walker,off,17,2332.792,1291.358,0.014008,1.9926,0.5042
walker,off,18,3307.248,1523.709,0.014056,2.021,0.5384
walker,off,19,1151.827,765.031,0.01419,1.9995,0.4829
walker,off,20,2541.677,1088.254,0.013562,1.9263,0.5293
walker,off,21,1878.172,1286.582,0.013992,1.919,0.5538
walker,off,22,1152.644,745.607,0.014017,1.9141,0.4608
walker,off,23,1616.947,868.712,0.014183,2.0237,0.4649
walker,off,24,1982.838,852.526,0.013859,1.9508,0.5258
walker,off,25,1564.502,717.929,0.014028,1.9941,0.4735
walker,off,26,1999.023,824.33,0.014675,1.9787,0.4671
walker,off,27,906.971,568.193,0.013423,1.9219,0.4249
walker,off,28,2203.398,863.445,0.015179,2.0265,0.4873
walker,off,29,2303.405,1318.98,0.013132,1.9012,0.5577
walker,off,30,1771.23,906.51,0.014099,1.8996,0.484
walker,off,31,1778.482,1035.22,0.013959,1.9257,0.4934
walker,off,32,3582.151,1386.247,0.014405,2.0278,0.5047
walker,off,33,1713.386,976.572,0.013873,1.9996,0.4897
walker,off,34,681.464,528.66,0.01402,1.9361,0.446
walker,off,35,1351.236,789.373,0.014508,1.9763,0.4757
hopper,on,0,2015.445,1297.332,0.014324,2.0657,0.3687
hopper,on,1,2235.788,1695.754,0.013784,2.0242,0.3971
hopper,on,2,1750.321,1596.512,0.013899,1.939,0.3667
hopper,on,3,3056.462,1565.088,0.013387,2.0362,0.381
hopper,on,4,3307.206,2045.357,0.013705,1.9565,0.3985
hopper,on,5,2031.617,1791.356,0.014959,2.0381,0.3797
hopper,on,6,2057.335,2019.475,0.013352,1.9155,0.3521
hopper,on,7,1384.087,1670.612,0.014421,2.0333,0.3324
hopper,on,8,2154.12,1918.018,0.013861,1.9131,0.3818
hopper,on,9,2757.823,2259.735,0.012622,1.9583,0.6009
hopper,on,10,2684.184,1870.97,0.01417,2.0462,0.4183
hopper,on,11,2457.663,2256.518,0.013566,2.0113,0.5565
hopper,on,12,1592.651,1518.024,0.014318,1.9284,0.3263
hopper,on,13,2572.543,1902.579,0.013458,2.0365,0.3914
hopper,on,14,1350.986,1507.732,0.01401,2.0068,0.3367
hopper,on,15,3237.259,1730.142,0.013323,2.0366,0.4005
hopper,on,16,2176.836,1987.697,0.014154,1.998,0.429
hopper,on,17,2530.104,1612.91,0.014217,1.9213,0.4149
hopper,on,18,3170.194,1956.775,0.014323,2.007,0.3987
hopper,on,19,1467.311,1263.062,0.014059,1.9766,0.3393
hopper,on,20,2944.302,1851.077,0.013538,1.9284,0.4062
hopper,on,21,3156.006,1669.429,0.013939,2.0156,0.3853
hopper,on,22,3288.442,1792.127,0.013708,1.9658,0.3624
hopper,on,23,2887.262,1654.306,0.013829,1.965,0.3795
hopper,on,24,2520.987,1403.197,0.013946,2.0311,0.3033
hopper,on,25,1995.102,1752.984,0.013195,2.0223,0.348
hopper,on,26,2346.864,1844.459,0.01405,2.0411,0.3718
hopper,on,27,2784.105,1813.323,0.014016,1.938,0.4125
hopper,on,28,1841.822,1880.522,0.014227,2.0525,0.4254
hopper,on,29,2036.337,1624.792,0.01308,1.9297,0.3227
hopper,on,30,3055.406,1734.809,0.014697,1.9912,0.3976
hopper,on,31,2801.131,2028.282,0.01399,1.9222,0.4347
hopper,on,32,3163.367,1981.672,0.014754,2.112,0.4038
hopper,on,33,1559.546,1063.024,0.014673,2.0635,0.3897
hopper,on,34,3524.127,2156.258,0.013814,2.0297,0.4179
hopper,on,35,1564.562,1584.452,0.01359,2.0627,0.3536
hopper,on,36,1553.925,1053.071,0.012227,1.9478,0.574
hopper,on,37,1829.513,2183.948,0.014119,2.066,0.4188
hopper,on,38,2293.531,1989.459,0.014577,2.0528,0.3589
hopper,on,39,1431.742,1761.447,0.014478,1.9519,0.4338
hopper,off,0,1593.716,1475.919,0.014909,2.0739,0.4236
hopper,off,1,1848.905,1238.332,0.014073,1.9802,0.3693
hopper,off,2,950.127,313.805,0.007987,1.6788,0.7997
hopper,off,3,1705.788,1577.016,0.015497,2.1422,0.3513
hopper,off,4,1533.934,1499.888,0.016168,2.1446,0.3964
hopper,off,5,1995.518,690.695,0.010036,1.8138,0.5088
hopper,off,6,2603.012,1634.349,0.014404,2.0566,0.4244
hopper,off,7,1081.179,1123.253,0.015579,2.0861,0.3875
hopper,off,8,1901.446,1626.19,0.015544,2.0841,0.376
hopper,off,9,2209.927,1544.724,0.014787,1.9858,0.4499
hopper,off,10,1677.684,1598.736,0.014791,2.1599,0.3931
hopper,off,11,1267.551,776.428,0.014343,2.0123,0.3844
hopper,off,12,2385.91,1097.059,0.011975,1.8343,0.4657
hopper,off,13,2453.999,1501.796,0.014265,2.0368,0.4383
hopper,off,14,2264.919,1287.568,0.015301,2.1052,0.3337
hopper,off,15,1813.784,1766.026,0.015128,2.0041,0.4808
hopper,off,16,1756.305,896.767,0.011441,1.9278,0.5348
hopper,off,17,2162.519,1323.353,0.014262,2.1144,0.4066
hopper,off,18,1309.619,1546.575,0.015116,2.0984,0.4148
hopper,off,19,2886.625,1539.269,0.01563,2.0228,0.3778
hopper,off,20,2323.731,1195.143,0.014724,2.0229,0.4349
hopper,off,21,417.076,280.124,0.014228,2.034,0.2934
hopper,off,22,1813.093,1533.449,0.01461,2.0091,0.4463
hopper,off,23,2469.554,1469.079,0.01605,2.1683,0.3763
hopper,off,24,2544.636,1476.639,0.016153,2.0743,0.422
hopper,off,25,2272.88,1720.126,0.01511,2.1633,0.4403
hopper,off,26,2629.524,1240.28,0.014962,2.1093,0.3735
hopper,off,27,1291.835,1443.328,0.015222,2.0443,0.3722
hopper,off,28,2261.005,1286.318,0.014466,1.9663,0.4203
hopper,off,29,1776.115,1324.306,0.015034,2.1424,0.4329
hopper,off,30,1676.466,1493.248,0.014368,2.1243,0.4528
hopper,off,31,1718.055,1513.939,0.015407,2.1207,0.3996
hopper,off,32,2324.938,1657.389,0.01529,2.0658,0.4015
hopper,off,33,1980.565,1469.878,0.02127,2.1344,0.3688
hopper,off,34,3100.798,1650.571,0.016196,2.1468,0.4044
hopper,off,35,2087.852,1178.692,0.016,2.0013,0.3572
hopper,off,36,2029.421,1479.758,0.014272,2.0126,0.3821
hopper,off,37,2302.12,1551.491,0.015011,2.1019,0.3951
hopper,off,38,1463.151,1440.945,0.014761,2.0793,0.3437
humanoid,on,0,569.449,480.551,0.041849,3.0486,0.6586
humanoid,on,1,580.485,476.825,0.043318,3.0907,0.6604
humanoid,on,2,728.548,528.621,0.0441,3.2523,0.6302
humanoid,on,3,631.412,494.487,0.043443,3.2387,0.665
humanoid,on,4,633.22,478.927,0.042962,2.9288,0.6638
humanoid,on,5,734.71,558.875,0.042027,2.9783,0.6651
humanoid,on,6,618.257,511.054,0.041999,2.8391,0.6656
humanoid,on,7,606.608,470.602,0.043094,3.0004,0.6656
humanoid,on,8,674.083,511.098,0.042815,2.9833,0.6629
humanoid,on,9,567.918,458.329,0.043772,3.2394,0.6764
humanoid,on,10,572.816,462.995,0.043213,3.0369,0.6726
humanoid,on,11,685.161,507.764,0.042841,2.8594,0.6605
humanoid,on,12,614.399,491.854,0.042315,2.9292,0.6763
humanoid,on,13,734.244,549.899,0.039943,3.0846,0.6749
humanoid,on,14,641.677,486.738,0.043047,2.8778,0.6753
humanoid,on,15,1135.193,716.036,0.043432,3.0935,0.6436
humanoid,on,16,736.27,534.708,0.04088,2.9007,0.6838
humanoid,on,17,515.399,435.292,0.041389,2.9277,0.687
humanoid,on,18,916.056,631.4,0.042612,3.1816,0.67
humanoid,on,19,787.164,553.503,0.04111,2.7786,0.6666
humanoid,on,20,693.835,518.865,0.042106,3.1841,0.6608
humanoid,on,21,647.781,480.418,0.042347,2.9439,0.6858
humanoid,on,22,1314.497,726.45,0.040843,2.7577,0.6477
humanoid,on,23,886.154,606.448,0.043273,2.9304,0.6615
humanoid,on,24,816.532,535.458,0.042296,2.8798,0.6549
humanoid,on,25,630.013,504.671,0.043949,3.0129,0.6744
humanoid,on,26,669.126,512.016,0.043139,3.0226,0.6607
humanoid,on,27,648.475,499.291,0.042174,2.8101,0.6693
humanoid,on,28,778.664,560.879,0.041573,2.9955,0.6612
humanoid,on,29,664.948,505.462,0.042776,3.12,0.6712
humanoid,on,30,829.461,590.561,0.044014,3.2372,0.6475
humanoid,on,31,539.356,443.476,0.042783,2.9139,0.6803
humanoid,on,32,637.297,493.881,0.041129,3.1816,0.6603
humanoid,on,33,567.791,470.573,0.044347,3.028,0.6719
humanoid,on,34,808.064,545.199,0.041616,3.0841,0.6686
humanoid,on,35,644.485,507.28,0.040897,2.9786,0.6732
humanoid,on,36,561.29,472.625,0.043423,3.1932,0.6663
humanoid,on,37,666.071,505.531,0.043094,3.1312,0.6596
humanoid,on,38,634.377,489.419,0.041249,3.0862,0.6884
humanoid,on,39,669.899,506.691,0.041115,3.0006,0.6802
humanoid,off,0,444.448,374.679,0.067279,6.2209,0.6523
humanoid,off,1,437.855,366.633,0.066712,5.67,0.6586
humanoid,off,2,446.72,381.581,0.066712,5.0748,0.6462
humanoid,off,3,422.653,374.095,0.06944,5.6485,0.6388
humanoid,off,4,424.757,369.142,0.070492,6.2213,0.6266
humanoid,off,5,432.734,365.726,0.070905,6.2655,0.635
humanoid,off,6,420.975,363.49,0.06635,5.5033,0.6496
humanoid,off,7,456.761,383.757,0.065071,5.4799,0.6342
humanoid,off,8,434.396,369.624,0.063868,5.2793,0.6476
humanoid,off,9,418.128,365.76,0.067009,5.2036,0.6509
humanoid,off,10,458.012,395.602,0.063905,5.8584,0.6688
humanoid,off,11,402.279,360.373,0.06994,5.7446,0.6433
humanoid,off,12,415.785,371.928,0.063217,4.9626,0.6448
humanoid,off,13,433.863,396.139,0.067051,5.5691,0.6529
humanoid,off,14,417.109,370.885,0.06551,6.3714,0.6521
humanoid,off,15,442.084,406.541,0.062692,5.3735,0.6428
humanoid,off,16,458.513,394.156,0.066965,5.5572,0.6587
humanoid,off,17,439.598,386.717,0.068603,5.8028,0.6485
humanoid,off,18,433.866,381.37,0.065231,5.519,0.6474
humanoid,off,19,422.697,362.701,0.070178,5.478,0.6697
humanoid,off,20,420.455,371.769,0.063952,5.0687,0.6422
humanoid,off,21,430.622,371.078,0.068108,5.1129,0.6566
humanoid,off,22,417.42,357.6,0.069526,5.3838,0.6453
humanoid,off,23,454.508,401.206,0.065224,5.0841,0.6496
humanoid,off,24,430.775,368.083,0.066939,5.0796,0.6553
humanoid,off,25,468.109,395.23,0.0594,5.1838,0.6587
humanoid,off,26,427.656,368.168,0.068369,5.5249,0.6383
humanoid,off,27,395.485,355.119,0.070726,5.7693,0.641
humanoid,off,28,455.298,382.639,0.066553,4.8713,0.653
humanoid,off,29,442.13,361.323,0.068018,5.5886,0.6565
humanoid,off,30,449.888,380.285,0.06337,5.4896,0.6526
humanoid,off,31,439.313,377.54,0.069887,5.7955,0.6605
humanoid,off,32,430.12,377.777,0.06711,6.5593,0.6625
humanoid,off,33,448.69,377.202,0.063133,5.377,0.6566
humanoid,off,34,451.597,389.397,0.066988,5.3648,0.6537
humanoid,off,35,429.227,359.894,0.067442,6.2316,0.6449
humanoid,off,36,418.963,364.72,0.068821,5.4772,0.6549
humanoid,off,37,482.076,401.582,0.064353,5.4328,0.635
humanoid,off,38,432.681,371.362,0.065068,5.1641,0.672
G47_EOF

echo "== applying opt-in code changes"
python patch_code.py "$REPO/src"
python -m py_compile "$REPO/src/policy_gradients/steps.py" "$REPO/src/policy_gradients/agent.py" "$REPO/src/policy_gradients/models.py"
echo "== generating configs"
python make_configs.py
python make_configs.py --smoke
echo
echo "Setup done. Next steps (in $REPO/configs):"
echo "  1) smoke test:   bash run_mech.sh --smoke D E F G"
echo "  2) real runs:    nohup bash run_mech.sh D > logs/mech_master_D.log 2>&1 &   (or C, E, F, G; one experiment per person)"
echo "  3) saturation:   python measure_saturation.py"
echo "  4) analysis:     python analyze_mech.py baseline_per_run.csv"
