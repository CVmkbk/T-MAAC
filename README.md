# T-MAAC

Official implementation of the KDD 2022 paper *Stabilizing Voltage in Power Distribution Networks via Multi-Agent Reinforcement Learning with Transformer*.

This repository is built on top of [MAPDN](https://github.com/Future-Power-Networks/MAPDN) and keeps the T-MAAC-specific transformer actor, auxiliary-task training, `wandb` support, and transition-model-related hooks.

It now also includes a first runnable **T-MAAC + GAMARL fusion variant** for Volt/Var Control:

- keep the original T-MAAC actor:
  - node-tokenized observations
  - regional Transformer encoder
  - embedding aggregation
  - GRU policy head
  - original voltage-violation auxiliary task
- upgrade the critic to a physics-guided Graph-Transformer critic:
  - agent graph from sensitivity + topology
  - threshold sparsification with `tau`
  - optional auxiliary edges for connectivity
  - additive physics bias in attention scores
- add a minimal actor-side enhancement:
  - regional topology mask can be upgraded to topology/sensitivity attention bias
- extend the auxiliary task:
  - original voltage-violation prediction
  - optional next-step voltage deviation prediction
- keep reward backward-compatible:
  - default `reward_type: tmaac`
  - optional `reward_type: eg`

## Installation

Create the environment from the repository root:

```bash
conda env create -f environment.yml
conda activate t-maac
```

The default environment uses CPU `torch==2.9.0`. If you want GPU acceleration, install the matching PyTorch build manually after activation. Example for CUDA 12.8:

```bash
pip install torch==2.9.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Basic sanity checks:

```bash
python train.py --help
python test.py --help
```

## Dataset

We use the MAPDN voltage-control dataset.

1. Download `voltage_control_data.zip` from [Hugging Face](https://huggingface.co/datasets/hsvgbkhgbv/Multi-Agent-Power-Distribution-Networks/resolve/main/voltage_control_data.zip).
2. Unzip it and keep:
   - `case33_3min_final`
   - `case141_3min_final`
   - `case322_3min_final`
3. Place them under:

```text
environments/var_voltage_control/data/
```

The final layout should look like:

```text
environments/var_voltage_control/data/case33_3min_final
environments/var_voltage_control/data/case141_3min_final
environments/var_voltage_control/data/case322_3min_final
```

## Available Algorithms

- `icstransmaddpg`: original T-MAAC-style transformer MADDPG
- `icstransmatd3`: original T-MAAC-style transformer MATD3
- `phyicstransmaddpg`: fusion variant, T-MAAC actor + physics-guided Graph-Transformer critic
- `phyicstransmatd3`: fusion variant, T-MAAC actor + physics-guided Graph-Transformer critic with MATD3

The new fusion presets are defined in:

- `args/alg_args/phyicstransmaddpg.yaml`
- `args/alg_args/phyicstransmatd3.yaml`

## Quick Start

Original T-MAAC example:

```bash
python train.py --alg icstransmaddpg --alias base_run --mode distributed --scenario case141_3min_final --qweight 0.01 --voltage-barrier-type l2 --save-path ./trial
```

Fusion algorithm example:

```bash
python train.py --alg phyicstransmaddpg --alias fusion_run --mode distributed --scenario case141_3min_final --qweight 0.01 --voltage-barrier-type l2 --save-path ./trial
```

After training, test the saved checkpoint:

```bash
python test.py --save-path ./trial/model_save --alg phyicstransmaddpg --alias fusion_run --mode distributed --scenario case141_3min_final --qweight 0.01 --voltage-barrier-type l2 --test-mode test_data
```

For `case322_3min_final`, we recommend `--qweight 0.1`.

For a quick one-day test:

```bash
python test.py --save-path ./trial/model_save --alg phyicstransmaddpg --alias fusion_run --mode distributed --scenario case33_3min_final --qweight 0.1 --voltage-barrier-type l1 --test-mode single --test-day 10
```

## Physics Priors and Fallback Behavior

The fusion implementation expects these environment-side priors:

- `agent_sens_adj`: agent-level sensitivity adjacency, shape `(n_agent, n_agent)`
- `agent_topology_adj`: agent-level topology adjacency, shape `(n_agent, n_agent)`
- `local_bus_sens`: local bus sensitivity bias for actor attention, shape `(n_agent, max_obs_bus, max_obs_bus)`
- `auxiliary_edges`: optional extra agent edges for graph connectivity, shape `(n_agent, n_agent)`

For the current `var_voltage_control` environment, these priors are generated automatically at environment initialization.

If a prior is missing, the code falls back automatically:

- no `agent_sens_adj` or `agent_topology_adj`: critic falls back toward the original Transformer critic behavior
- no `local_bus_sens`: actor falls back toward the original topology-mask behavior
- `use_physics_graph=False`, `use_sens_bias=False`, `use_physics_aux=False`: close to the original T-MAAC path

## Important Config Options

Common fusion options in `args/default.yaml`:

- `tau`: sensitivity threshold for sparsifying the agent graph
- `lambda_topo`: topology-bias weight in attention
- `lambda_sens`: sensitivity-bias weight in attention
- `use_physics_graph`: enable physics-guided critic graph
- `use_sens_bias`: enable actor-side local sensitivity bias
- `use_physics_aux`: enable the extra physics auxiliary task
- `reward_type`: `tmaac` or `eg`
- `auxiliary_main_weight`: weight of the original voltage-violation auxiliary loss
- `auxiliary_physics_weight`: weight of the added physics auxiliary loss

Reward selection:

- `reward_type: tmaac`: original T-MAAC reward
- `reward_type: eg`: GAMARL-style exponential voltage penalty reward

To switch reward type, edit the chosen algorithm yaml, for example:

```yaml
reward_type: "eg"
```

## Implementation Notes

- The actor was intentionally kept close to the original T-MAAC design.
- The critic is still Transformer-based. It was not replaced by a pure GAT critic.
- The auxiliary task remains in the training loop and was extended in a minimal way.
- `transition.model` hooks are still preserved, but loaded only when available.
- `wandb` logging is still supported and remains optional.

## Minimal Validation

The current codebase has been minimally validated with the updated runtime stack:

- `environment.yml` parses correctly
- `python train.py --help` passes
- `python test.py --help` passes
- key modules import successfully
- the new fusion algorithm can:
  - build environment physics priors
  - run `policy/value/auxiliary` forward
  - complete a minimal smoke train
  - save and reload a checkpoint
  - complete a `test.py` single-day run on `case33_3min_final`

## Known Limits

- The current physics priors are computed once at environment initialization and are not yet refreshed online at every step.
- The added physics auxiliary task currently uses next-step voltage deviation prediction to keep the implementation simple.
- This is a first runnable fusion version focused on compatibility and minimal invasive integration, not yet a fully paper-matched reproduction of every GAMARL detail.

## Repository Usage Notes

- Run `train.py` and `test.py` from the repository root.
- Docker files are not required for the normal workflow here.
- TensorBoard logs are written under `tensorboard/`.
- Checkpoints are written under `model_save/`.
- Test outputs are written under `test_record/`.
