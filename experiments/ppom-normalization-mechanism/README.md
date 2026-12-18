# PPO-M / TRPO normalization mechanism experiments

Configs, scripts and summary results for the mechanism study of why PPO-M and TRPO
degrade when `norm_states=False` (Section 4 of the report).

## Contents

- `configs/`  experiment configs (`mech_*`) and 3-iteration smoke tests (`smoke_*`)
- `scripts/`  config generators, `run_mech.sh`, saturation measurement, result analysis
- `results/`  `mechanism_results.csv` (per-run summary)
- `patch/`    `mechanism_switches.patch`: adds the opt-in switches
              `kl_early_stop`, `policy_obs_norm`, `value_obs_norm` (all default to off)

## Notes

- The experiments were run on Renku (MuJoCo 2.0) from inside `implementation-matters/configs/`.
  The scripts contain Renku-specific absolute paths and are provided as a record of what was run.
- Raw run outputs (`store.h5`, TensorBoard logs) are not included.
