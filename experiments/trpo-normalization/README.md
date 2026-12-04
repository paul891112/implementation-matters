# TRPO observation normalization

## Training with raw observations

The [Walker2d-v2](../../configs/walker_trpo_norm_states_false.py), [Hopper-v2](../../configs/hopper_trpo_norm_states_false.py) and [Humanoid-v2](../../configs/humanoid_trpo_norm_states_false.py) presets each add one setting to the released TRPO configuration:

```python
"norm_states": [False],
```

Each task used 40 training seeds. The fixed KL bounds were 0.04 for Walker2d, 0.13 for Hopper and 0.07 for Humanoid.

## Humanoid actor/critic mini experiment

The two additional groups trained with raw actor inputs and normalized critic inputs, or normalized actor inputs and raw critic inputs. Each group used seeds 0–39, with 488 updates of 2,048 training transitions per seed.

| File | Purpose |
| --- | --- |
| [split_inputs.py](mini-experiment/code/split_inputs.py) | Routes observations independently to the actor and critic. |
| [run_one.py](mini-experiment/code/run_one.py) | Trains one group and seed against the archived base implementation. |
| [run_queue.py](mini-experiment/code/run_queue.py) | Runs the 80 mixed-condition jobs and aggregates their final-five training returns. |
| [preflight.py](mini-experiment/code/preflight.py) | Checks routing and agreement with the released controls before training. |
| [protocol.json](mini-experiment/protocol.json) | Records seeds, training budget and source hashes. |
| [aggregate.json](mini-experiment/aggregate.json) | Contains per-seed returns, group means and bootstrap intervals. |

The runner takes `--code-root` pointing to the original `humanoid-split-norm-study/base-code` directory. The archived base and legacy MuJoCo environment are available in the team's [Renku project](https://renkulab.io/p/a-case-study-on-ppo-and-trpo/ppo-trpo-replication).

## View saved outputs

| Notebook | Contents |
| --- | --- |
| [TRPO Learning Curves](TRPO_Learning_Curves.ipynb) | Raw and smoothed training returns across the three tasks. |
| [Normalization Diagnostics](Normalization_Diagnostics.ipynb) | Observation scales, actor and critic activations, and critic fit. |
| [TRPO Update Diagnostics](TRPO_Update_Diagnostics.ipynb) | Policy update diagnostics and uncertainty across trained models. |

Open the notebooks directly on GitHub to view their embedded figures. Re-executing their comment-only cells in Jupyter clears the displayed output.
