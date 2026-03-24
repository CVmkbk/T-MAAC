# T-MAAC Actor + True GAMARL Critic

This repository keeps the original T-MAAC actor path and adds a new `gamarl_true` critic path for distributed Volt/Var control.

The configuration is now split into two layers:

- Base config: `args/alg_args/icstransmaddpg.yaml`
- GAMARL overlay: `args/alg_args/icstransmaddpg_gamarl_true.yaml`

The base file stays as the original T-MAAC setup, and the overlay switches the critic to `gamarl_true` and adds the graph-construction parameters.

## Installation

Create the environment from the repository root:

```bash
conda env create -f environment.yml
conda activate t-maac
```

Optional checks:

```bash
python train.py --help
python test.py --help
```

## Dataset

The code expects the MAPDN voltage-control dataset under:

`environments/var_voltage_control/data/`

Keep these folders:

- `case33_3min_final`
- `case141_3min_final`
- `case322_3min_final`

## What Is Implemented

The actor path is still the T-MAAC implementation in:

- [models/ics_trans_maddpg.py](models/ics_trans_maddpg.py)
- [transformer/transformer_encoder_adj.py](transformer/transformer_encoder_adj.py)
- [transformer/transformer_policy_head.py](transformer/transformer_policy_head.py)

The new critic path is:

- [critics/gamarl_gat_critic.py](critics/gamarl_gat_critic.py)
- [models/ics_trans_maddpg.py](models/ics_trans_maddpg.py)

The graph is built in the environment and passed into the critic through `train.py` and `test.py`:

- [environments/var_voltage_control/voltage_control_env.py](environments/var_voltage_control/voltage_control_env.py)
- [utilities/graph_utils.py](utilities/graph_utils.py)
- [train.py](train.py)
- [test.py](test.py)

## Critic Data Flow

The `gamarl_true` critic follows the GAMARL-style data path at the agent level:

1. Build the joint feature for each agent:
   `X_i = concat(obs_i, act_i)`
2. Project joint features with a linear layer.
3. Run GAT on the agent graph support `A`.
4. Predict per-agent reward value and per-agent cost value with shared heads.

In code, this is the `GAMARLTrueCritic` path in [critics/gamarl_gat_critic.py](critics/gamarl_gat_critic.py), and the graph support `A` comes from the Jacobian-based sensitivity graph built in the environment.

## Code Structure

- `models/ics_trans_maddpg.py`: actor/critic assembly, `value()`, `get_loss()`, target update
- `critics/gamarl_gat_critic.py`: `gamarl_gat` fallback critic and `gamarl_true` critic
- `environments/var_voltage_control/voltage_control_env.py`: Jacobian-based sensitivity graph construction
- `utilities/graph_utils.py`: threshold graph and auxiliary-edge construction
- `utilities/config_utils.py`: base config + overlay config loader
- `args/alg_args/icstransmaddpg.yaml`: original T-MAAC base config
- `args/alg_args/icstransmaddpg_gamarl_true.yaml`: GAMARL critic overlay config
- `check_gamarl_graph.py`: graph inspection script
- `check_gamarl_model.py`: lightweight model smoke test

## How The Graph Is Built

The `gamarl_true` path does not use the old shortest-path fallback graph.

The graph support is built as follows:

1. Run power flow with pandapower.
2. Read the full internal Jacobian `net._ppc["internal"]["J"]`.
3. Invert the full Jacobian and take the lower-right `Vm-Q` block.
4. Map the block to inverter buses only and compute:
   `S_ij = |dV_i / dQ_j|`
5. Apply the sensitivity threshold `tau` to form the base adjacency.
6. Compute electrical distance from line impedance magnitude in per-unit:
   `|z| = length_km * sqrt(r^2 + x^2) / z_base`
7. Add auxiliary edges by connecting disconnected graph components with the minimum electrical-distance edges.

The final graph output includes:

- `sensitivity_matrix`
- `threshold_adjacency`
- `auxiliary_edge_mask`
- `adjacency`
- `electrical_distance_matrix`

## Key Configuration

The original base config remains in [args/alg_args/icstransmaddpg.yaml](args/alg_args/icstransmaddpg.yaml).

The GAMARL critic overlay is in [args/alg_args/icstransmaddpg_gamarl_true.yaml](args/alg_args/icstransmaddpg_gamarl_true.yaml):

```yaml
"critic_type": "gamarl_true"
"critic_encoder": False
"sensitivity_tau": 0.01
"critic_graph_method": "jacobian"
"critic_graph_num_samples": 24
"critic_graph_q_reference": "zero"
"critic_graph_use_cache": True
"electrical_distance_metric": "z_pu_magnitude"
```

Useful command-line overrides:

- `--sensitivity-tau`
- `--graph-samples`

## Training

Example training command:

```bash
conda activate t-maac
python train.py --alg icstransmaddpg --alg-config icstransmaddpg_gamarl_true --alias gamarl_true_v1 --mode distributed --scenario case33_3min_final --qweight 0.1 --voltage-barrier-type l2 --sensitivity-tau 0.01 --graph-samples 24 --save-path ./trial
```

For `case141_3min_final`, use `--qweight 0.01`.

## Testing

Example test command for a saved checkpoint:

```bash
conda activate t-maac
python test.py --save-path ./trial/model_save --alg icstransmaddpg --alg-config icstransmaddpg_gamarl_true --alias gamarl_true_v1 --mode distributed --scenario case33_3min_final --qweight 0.1 --voltage-barrier-type l2 --sensitivity-tau 0.01 --graph-samples 24 --test-mode test_data
```

`test.py` loads:

`<save-path>/<env>-<scenario>-<mode>-<alg>-<voltage-barrier-type>-<alias>/model.pt`

## Graph Check

Inspect the constructed GAMARL graph without starting training:

```bash
conda activate t-maac
python check_gamarl_graph.py --alg icstransmaddpg --alg-config icstransmaddpg_gamarl_true --scenario case33_3min_final --mode distributed --tau 0.01 --graph-samples 24
```

This prints:

- agent buses
- sensitivity matrix
- threshold adjacency
- auxiliary edge mask
- final adjacency
- electrical distance matrix

To save the graph snapshot:

```bash
python check_gamarl_graph.py --alg icstransmaddpg --alg-config icstransmaddpg_gamarl_true --scenario case33_3min_final --mode distributed --tau 0.01 --graph-samples 24 --save-path ./graph_case33_tau001.npz
```

## Model Smoke Test

Run a lightweight forward/loss check for `gamarl_true` without the environment:

```bash
conda activate t-maac
python check_gamarl_model.py
```

## Notes

- `gamarl_true` is the main path for the true GAMARL critic.
- `gamarl_gat` is still present as the older fallback/debug critic path.
- The actor path is intentionally unchanged.
- Run commands from the repository root so relative paths resolve correctly.
