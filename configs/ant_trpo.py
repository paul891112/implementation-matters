"""New Ant task, NOT an author-provided/tuned Ant preset.

Transfer the released Walker TRPO settings, changing only the environment.
The AST loader in reproduce.py reads PARAMS without executing this file.
"""
PARAMS = {
    "game": ["Ant-v2"],
    "mode": ["trpo"],
    "out_dir": ["results/trpo_ant/agents"],
    "norm_rewards": ["none"],
    "initialization": ["xavier"],
    "anneal_lr": [False],
    "value_clipping": [False],
    "max_kl": [0.04],
    "max_kl_final": [0.04],
    "val_lr": [3e-4],
    "clip_rewards": [-1],
    "clip_observations": [-1],
    "cpu": [True],
    "advanced_logging": [False],
}
