import argparse
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = argparse.ArgumentParser(description="Train rl agent.")
    parser.add_argument(
        "--save-path",
        type=str,
        nargs="?",
        default="./",
        help="Please enter the directory of saving model.",
    )
    parser.add_argument(
        "--alg",
        type=str,
        nargs="?",
        default="maddpg",
        help="Please enter the alg name.",
    )
    parser.add_argument(
        "--env",
        type=str,
        nargs="?",
        default="var_voltage_control",
        help="Please enter the env name.",
    )
    parser.add_argument(
        "--alias",
        type=str,
        nargs="?",
        default="",
        help="Please enter the alias for exp control.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        nargs="?",
        default="distributed",
        help="Please enter the mode: distributed, decentralised or centralised.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        nargs="?",
        default="case33_3min_final",
        help="Please input the valid name of an environment scenario.",
    )
    parser.add_argument(
        "--qweight",
        type=float,
        nargs="?",
        default=0.1,
        help="Please input the q weight of env: 0.01 for case141 and 0.1 for case322",
    )
    parser.add_argument(
        "--voltage-barrier-type",
        type=str,
        nargs="?",
        default="l1",
        help="Please input the valid voltage barrier type: l1, courant_beltrami, l2, bowl or bump.",
    )
    parser.add_argument(
        "--season",
        type=str,
        nargs="?",
        default="all",
        help="Please input the season: all, summer or winter.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. Command line value overrides args/default.yaml.",
    )
    parser.add_argument("--wandb", action="store_true")
    return parser


def resolve_path(path_str):
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def load_yaml(path):
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main():
    parser = build_parser()
    argv = parser.parse_args()

    default_config_dict = load_yaml(REPO_ROOT / "args" / "default.yaml")
    seed = argv.seed if argv.seed is not None else default_config_dict.get("seed", None)
    default_config_dict["seed"] = seed

    from utilities.seed import set_global_seed

    set_global_seed(seed)

    import torch as th
    from tensorboardX import SummaryWriter

    from models.model_registry import Model, Strategy
    from environments.var_voltage_control.voltage_control_env import VoltageControl
    from utilities.util import convert, dict2str
    from utilities.trainer import PGTrainer

    env_config_dict = load_yaml(REPO_ROOT / "args" / "env_args" / f"{argv.env}.yaml")["env_args"]
    alg_config_dict = load_yaml(REPO_ROOT / "args" / "alg_args" / f"{argv.alg}.yaml")["alg_args"]
    data_path = Path(env_config_dict["data_path"])
    if not data_path.is_absolute():
        data_path = (REPO_ROOT / data_path).resolve()
    env_config_dict["data_path"] = str(data_path.parent / argv.scenario)
    net_topology = argv.scenario

    assert net_topology in [
        "case33_3min_final",
        "case141_3min_final",
        "case322_3min_final",
    ], f"{net_topology} is not a valid scenario."
    if argv.scenario == "case33_3min_final":
        env_config_dict["action_bias"] = 0.0
        env_config_dict["action_scale"] = 0.8
    elif argv.scenario == "case141_3min_final":
        env_config_dict["action_bias"] = 0.0
        env_config_dict["action_scale"] = 0.6
    elif argv.scenario == "case322_3min_final":
        env_config_dict["action_bias"] = 0.0
        env_config_dict["action_scale"] = 0.8

    assert argv.mode in ["distributed", "decentralised", "centralised"], (
        "Please input the correct mode, e.g. distributed, decentralised or centralised."
    )
    env_config_dict["mode"] = argv.mode
    env_config_dict["voltage_loss_type"] = argv.voltage_barrier_type
    env_config_dict["voltage_barrier_type"] = argv.voltage_barrier_type
    env_config_dict["reward_type"] = alg_config_dict.get("reward_type", env_config_dict.get("reward_type", "tmaac"))
    for key in [
        "eg_reward_alpha",
        "eg_reward_beta",
        "eg_reward_c",
        "eg_reward_d",
        "eg_reward_sigma",
        "sensitivity_delta",
    ]:
        if key in alg_config_dict:
            env_config_dict[key] = alg_config_dict[key]

    assert argv.season in ["all", "summer", "winter"], (
        "Please input the correct season, e.g. all, summer or winter."
    )
    env_config_dict["season"] = argv.season
    env_config_dict["q_weight"] = argv.qweight
    env_config_dict["seed"] = seed

    if argv.env == "var_voltage_control":
        env = VoltageControl(env_config_dict)
        env.seed(seed)
        default_config_dict["continuous"] = True
    else:
        raise NotImplementedError(f"Unsupported environment: {argv.env}")
    alg_config_dict["action_scale"] = env_config_dict["action_scale"]
    alg_config_dict["action_bias"] = env_config_dict["action_bias"]

    log_name = "-".join(
        [
            argv.env,
            net_topology,
            argv.mode,
            argv.alg,
            argv.voltage_barrier_type,
            argv.alias,
        ]
    )
    alg_config_dict = {**default_config_dict, **alg_config_dict}
    alg_config_dict["cuda"] = bool(alg_config_dict.get("cuda", False) and th.cuda.is_available())
    runtime_config_dict = dict(alg_config_dict)
    runtime_config_dict["agent_num"] = env.get_num_of_agents()
    runtime_config_dict["obs_size"] = env.get_obs_size()
    runtime_config_dict["obs_bus_dim"] = env.get_obs_dim()
    runtime_config_dict["obs_bus_num"] = env.get_obs_bus_num()
    runtime_config_dict["action_dim"] = env.get_total_actions()
    runtime_config_dict["bus_num"] = env.get_num_of_buses()
    runtime_config_dict["region_num"] = env.get_num_of_regions()
    runtime_config_dict["constraint_mask"] = env.get_constraint_mask()
    runtime_config_dict["agent2region"] = env.get_agent2region()
    runtime_config_dict["agent_index_in_obs"] = env.get_agent_index_in_obs()
    runtime_config_dict["region_adj"] = env.get_region_adj()
    runtime_config_dict["agent_sens_adj"] = env.get_agent_sens_adj()
    runtime_config_dict["local_bus_sens"] = env.get_local_bus_sens()
    runtime_config_dict["agent_topology_adj"] = env.get_agent_topology_adj()
    runtime_config_dict["auxiliary_edges"] = env.get_auxiliary_agent_edges()
    runtime_config_dict["v_upper"] = env_config_dict["v_upper"]
    runtime_config_dict["v_lower"] = env_config_dict["v_lower"]

    constraint_model = None
    transition_model = None
    transition_model_linear = None
    try:
        from transition.model import transition_model as _transition_model
        from transition.model import transition_model_linear as _transition_model_linear

        transition_model = _transition_model
        transition_model_linear = _transition_model_linear
    except ImportError:
        pass

    if argv.wandb:
        try:
            import wandb
        except ImportError as exc:
            raise ImportError("wandb is required when using --wandb.") from exc

        wandb.init(
            project="mapdn_model-based",
            entity="chelly",
            name=log_name,
            group="_".join(log_name.split("_")[:-1]),
            save_code=True,
        )
        wandb.config.update(env_config_dict)
        wandb.config.update(alg_config_dict)
        if wandb.run is not None:
            wandb.run.log_code(str(REPO_ROOT))

    args = convert(runtime_config_dict)

    save_root = resolve_path(argv.save_path)
    model_dir = save_root / "model_save" / log_name
    tensorboard_dir = save_root / "tensorboard" / log_name
    model_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    for file_path in tensorboard_dir.iterdir():
        if file_path.is_file():
            file_path.unlink()

    logger = SummaryWriter(str(tensorboard_dir))

    model = Model[argv.alg]
    strategy = Strategy[argv.alg]

    printable_config = {
        key: value
        for key, value in runtime_config_dict.items()
        if key not in {"agent_sens_adj", "local_bus_sens", "agent_topology_adj", "auxiliary_edges"}
    }
    print(f"{convert(printable_config)}\n")

    if strategy == "pg":
        train = PGTrainer(args, model, env, logger, constraint_model)
    elif strategy == "q":
        raise NotImplementedError("This needs to be implemented.")
    else:
        raise RuntimeError("Please input the correct strategy, e.g. pg or q.")

    with open(tensorboard_dir / "log.txt", "w", encoding="utf-8") as file:
        alg_args2str = dict2str(alg_config_dict, "alg_params")
        env_args2str = dict2str(env_config_dict, "env_params")
        file.write(alg_args2str + "\n")
        file.write(env_args2str + "\n")

    for i in range(args.train_episodes_num):
        stat = {}
        train.run(stat, i)
        train.logging(stat, argv.wandb)
        if i % args.save_model_freq == args.save_model_freq - 1:
            train.print_info(stat)
            th.save(
                {"model_state_dict": train.behaviour_net.state_dict()},
                model_dir / "model.pt",
            )
            print("The model is saved!\n")

    logger.close()


if __name__ == "__main__":
    main()
