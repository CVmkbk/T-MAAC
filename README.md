# T-MAAC

This is the official implementation of the paper Stabilizing Voltage in Power Distribution Networks via Multi-Agent Reinforcement Learning with Transformer (KDD 2022 Research Track).

T-MAAC is built on top of [MAPDN](https://github.com/Future-Power-Networks/MAPDN). This repository keeps the T-MAAC-specific transformer models, algorithm changes, wandb support, and transition-model-related hooks, while updating the runtime environment to match the current MAPDN dependency baseline.

## Installation

Create the conda environment from the repository root:

```bash
conda env create -f environment.yml
conda activate t-maac
```

The default `environment.yml` uses CPU PyTorch 2.9.0, matching the current MAPDN baseline. If you want GPU acceleration, install the matching CUDA build of PyTorch manually after activating the environment. For example, for CUDA 12.8:

```bash
pip install torch==2.9.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Optional sanity checks:

```bash
python train.py --help
python test.py --help
```

## Downloading the Dataset

We use the MAPDN voltage-control dataset.

1. Download `voltage_control_data.zip` from [Hugging Face](https://huggingface.co/datasets/hsvgbkhgbv/Multi-Agent-Power-Distribution-Networks/resolve/main/voltage_control_data.zip).
2. Unzip it and keep these folders:
   - `case33_3min_final`
   - `case141_3min_final`
   - `case322_3min_final`
3. Create `environments/var_voltage_control/data/` under this repository.
4. Move the three folders into `environments/var_voltage_control/data/`.

## Minimal Run Steps

From the repository root:

```bash
conda activate t-maac
python train.py --alg icstransmaddpg --alias example_0 --mode distributed --scenario case141_3min_final --qweight 0.01 --voltage-barrier-type l2 --save-path ./trial
```

After training, test the saved checkpoint:

```bash
python test.py --save-path ./trial/model_save --alg icstransmaddpg --alias example_0 --mode distributed --scenario case141_3min_final --qweight 0.01 --voltage-barrier-type l2 --test-mode test_data
```

For `case322_3min_final`, we recommend `--qweight 0.1`.

## Main Arguments

- `--alg`: MARL algorithm, e.g. `maddpg`, `matd3`, `icstransmaddpg`, `icstransmatd3`.
- `--alias`: Alias used to distinguish experiments.
- `--mode`: Environment mode, e.g. `distributed`, `decentralised`, `centralised`.
- `--scenario`: Scenario name, e.g. `case141_3min_final`, `case322_3min_final`.
- `--qweight`: Weight of reactive power penalty. We recommend `0.01` for case141 and `0.1` for case322.
- `--voltage-barrier-type`: Voltage barrier function, e.g. `l1`, `l2`, `bowl`.
- `--save-path`: Root directory for saved models and tensorboard logs.
- `--season`: Training season subset, e.g. `all`, `summer`, `winter`.
- `--wandb`: Enable wandb logging if wandb is installed and configured.

Testing only:

- `--test-mode`: `single`, `batch`, or `test_data`.
- `--test-day`: The day used by `single` mode.
- `--render`: Enable environment rendering.

## Notes

- Run `train.py` and `test.py` from the repository root so relative dataset paths match the README examples.
- The repository keeps T-MAAC-specific transformer logic and does not revert those parts back to upstream MAPDN.
- The `transition.model` hook is still preserved in the training entrypoint, but it is loaded only when the optional transition model is actually available.
