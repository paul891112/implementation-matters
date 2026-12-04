"""Humanoid input-normalization factorial ablation, released TRPO training."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import hashlib
import json
from pathlib import Path
import sys

GROUPS = {'actor_off_critic_on': (False, True),
          'actor_on_critic_off': (True, False),
          'both_on': (True, True), 'both_off': (False, False)}
VARIANT = 'humanoid_split_norm_v1'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--group', choices=GROUPS, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--updates', type=int, default=488)
    ap.add_argument('--released-control', action='store_true')
    args = ap.parse_args()
    sys.path.insert(0, str(args.code_root.resolve()))
    import reproduce as base
    import gym, mujoco_py, torch
    assert gym.__version__ == '0.15.7'
    assert mujoco_py.get_version() == '2.0.2.13' and mujoco_py.functions.mj_version() == 200
    assert torch.__version__ == '1.5.0+cpu'
    actor_norm, critic_norm = GROUPS[args.group]
    if args.released_control:
        assert actor_norm == critic_norm
    else:
        import split_inputs
        split_inputs.install()
    original_loader = base.load_preset
    def preset(name):
        p = original_loader(name)
        assert p['game'] == 'Humanoid-v2' and p['mode'] == 'trpo'
        assert p['value_calc'] == 'gae' and not p['share_weights']
        assert p['max_kl'] == p['max_kl_final'] == .07
        assert p['train_steps'] == 488 and p['t'] == 2048 and p['advanced_logging']
        p.update(norm_states=actor_norm or critic_norm,
                 actor_norm_states=actor_norm, critic_norm_states=critic_norm,
                 input_routing='released' if args.released_control else 'concatenated_actor_critic_views',
                 ablation_variant=VARIANT, ablation_group=args.group)
        return p
    base.load_preset = preset
    run_args = argparse.Namespace(preset='humanoid_trpo', backend='gym', iterations=None,
                                  updates=args.updates, output=args.output,
                                  trpo_kl_schedule='released')
    # Original runner retains GAE, logging rollouts, fixed KL, initialization,
    # optimization order, seeding, saving and return definition unchanged.
    base.run(run_args, args.seed)
    dest = args.output.resolve() / 'humanoid_trpo' / ('seed-' + str(args.seed))
    for name in ('summary.json', 'manifest.json'):
        p = dest / name
        record = json.loads(p.read_text())
        record.update(experiment_variant=VARIANT, ablation_group=args.group,
                      actor_norm_states=actor_norm, critic_norm_states=critic_norm,
                      released_control=args.released_control)
        if name == 'manifest.json':
            record['adapter_sha256'] = {n: sha(Path(__file__).parent / n)
                                       for n in ('split_inputs.py', 'run_one.py')}
            record['input_layout'] = '[actor observation, critic observation]; network dimensions unchanged'
            record['selected_changes'] = {'actor_norm_states': actor_norm,
                'critic_norm_states': critic_norm, 'activation': 'tanh_retained',
                'gae_bootstrap_mode': 'released', 'trpo_gradient_clipping': False,
                'kl_schedule': 'fixed', 'advanced_logging': 'released_enabled'}
        p.write_text(json.dumps(record, indent=2) + '\n')

if __name__ == '__main__':
    main()
