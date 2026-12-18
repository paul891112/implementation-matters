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
