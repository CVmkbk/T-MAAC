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
        nargs="?",
        default=None,
        help="Optional override for the global random seed.",
    )
    parser.add_argument(
        "--alg-config",
        type=str,
        nargs="?",
        default=None,
        help="Optional overlay config under args/alg_args or a YAML path.",
    )
    parser.add_argument(
        "--sensitivity-tau",
        type=float,
        nargs="?",
        default=None,
        help="Optional override for GAMARL sensitivity threshold tau.",
    )
    parser.add_argument(
        "--graph-samples",
        type=int,
        nargs="?",
        default=None,
        help="Optional override for the number of snapshots used to average the GAMARL sensitivity graph.",
    )
    parser.add_argument("--wandb", action="store_true")
    return parser


def resolve_path(path_str):
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def set_global_seed(seed):
    if seed is None:
        return

    import random
    import numpy as np
    import torch as th

    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed(seed)
        th.cuda.manual_seed_all(seed)
    if hasattr(th.backends, "cudnn"):
        th.backends.cudnn.deterministic = True
        th.backends.cudnn.benchmark = False


def load_yaml(path):
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main():
    parser = build_parser()
    argv = parser.parse_args()

    import torch as th
    from tensorboardX import SummaryWriter

    from models.model_registry import Model, Strategy
    from environments.var_voltage_control.voltage_control_env import VoltageControl
    from utilities.config_utils import load_alg_config
    from utilities.graph_utils import build_topology_fallback_agent_adj
    from utilities.util import convert, dict2str
    from utilities.trainer import PGTrainer

    env_config_dict = load_yaml(REPO_ROOT / "args" / "env_args" / f"{argv.env}.yaml")["env_args"]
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

    assert argv.season in ["all", "summer", "winter"], (
        "Please input the correct season, e.g. all, summer or winter."
    )
    env_config_dict["season"] = argv.season
    env_config_dict["q_weight"] = argv.qweight

    default_config_dict = load_yaml(REPO_ROOT / "args" / "default.yaml")
    seed = argv.seed if argv.seed is not None else default_config_dict.get("seed")
    default_config_dict["seed"] = seed
    env_config_dict["seed"] = seed
    set_global_seed(seed)

    if argv.env == "var_voltage_control":
        env = VoltageControl(env_config_dict)
        env.seed(seed)
        default_config_dict["continuous"] = True
    else:
        raise NotImplementedError(f"Unsupported environment: {argv.env}")

    alg_config_dict, loaded_alg_config_paths = load_alg_config(REPO_ROOT, argv.alg, argv.alg_config)
    if argv.sensitivity_tau is not None:
        alg_config_dict["sensitivity_tau"] = argv.sensitivity_tau
    if argv.graph_samples is not None:
        alg_config_dict["critic_graph_num_samples"] = argv.graph_samples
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

    alg_config_dict["agent_num"] = env.get_num_of_agents()
    alg_config_dict["obs_size"] = env.get_obs_size()
    alg_config_dict["obs_bus_dim"] = env.get_obs_dim()
    alg_config_dict["obs_bus_num"] = env.get_obs_bus_num()
    alg_config_dict["action_dim"] = env.get_total_actions()
    alg_config_dict["bus_num"] = env.get_num_of_buses()
    alg_config_dict["region_num"] = env.get_num_of_regions()
    alg_config_dict["constraint_mask"] = env.get_constraint_mask()
    alg_config_dict["agent2region"] = env.get_agent2region()
    alg_config_dict["agent_index_in_obs"] = env.get_agent_index_in_obs()
    alg_config_dict["region_adj"] = env.get_region_adj()
    if alg_config_dict["critic_type"] == "gamarl_true":
        critic_graph = env.build_critic_graph(alg_config_dict)
        alg_config_dict["critic_adj"] = critic_graph["adjacency"]
        alg_config_dict["critic_graph_source"] = critic_graph["critic_graph_source"]
        alg_config_dict["sensitivity_matrix"] = critic_graph["sensitivity_matrix"]
        alg_config_dict["threshold_adjacency"] = critic_graph["threshold_adjacency"]
        alg_config_dict["auxiliary_edge_mask"] = critic_graph["auxiliary_edge_mask"]
        alg_config_dict["electrical_distance_matrix"] = critic_graph["electrical_distance_matrix"]
        alg_config_dict["critic_agent_buses"] = critic_graph["agent_buses"]
    elif alg_config_dict["critic_type"] == "gamarl_gat":
        alg_config_dict["critic_adj"] = build_topology_fallback_agent_adj(env)
        alg_config_dict["critic_graph_source"] = "topology_fallback"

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

    args = convert(alg_config_dict)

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

    print(f"{args}\n")

    if strategy == "pg":
        train = PGTrainer(args, model, env, logger, constraint_model)
    elif strategy == "q":
        raise NotImplementedError("This needs to be implemented.")
    else:
        raise RuntimeError("Please input the correct strategy, e.g. pg or q.")

    with open(tensorboard_dir / "log.txt", "w", encoding="utf-8") as file:
        file.write(f"alg_config_files = {loaded_alg_config_paths}\n")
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
