import argparse
import pickle
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = argparse.ArgumentParser(description="Train rl agent.")
    parser.add_argument(
        "--save-path",
        type=str,
        nargs="?",
        default="./trial/model_save",
        help="Please enter the directory of saving model.",
    )
    parser.add_argument(
        "--alg",
        type=str,
        nargs="?",
        default="icstransmaddpg",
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
        default="k=1_3layer_actor_t_aux_critic_raw_t_6",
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
        default="case322_3min_final",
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
        default="l2",
        help="Please input the valid voltage barrier type: l1, courant_beltrami, l2, bowl or bump.",
    )
    parser.add_argument("--date-emb", action="store_true")
    parser.add_argument(
        "--test-mode",
        type=str,
        nargs="?",
        default="single",
        help="Please input the valid test mode: single, batch or test_data.",
    )
    parser.add_argument(
        "--test-day",
        type=int,
        nargs="?",
        default=199,
        help="Please input the day you would test if the test mode is single.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Activate the rendering of the environment.",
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


def test_one_step(net, env):
    import numpy as np
    import torch

    device = net.device
    net = net.to(device)
    obs, _ = env.reset()
    act = env.get_action()
    obs_reshape = torch.tensor(np.array(obs))[None, :, :].float().to(device)
    act_reshape = torch.tensor(np.array(act))[None, :, None].float().to(device)
    act_reshape, _, _ = net.policy(
        obs_reshape, last_hid=net.policy_dicts[0].init_hidden()
    )
    _, cost = net.value(obs_reshape, act_reshape)
    act = act_reshape.detach().squeeze().cpu().numpy()
    _, _, info = env.step(act)
    true_cost = info["percentage_of_v_out_of_control"]
    print(true_cost)
    print(cost)
    print("ok")


def main():
    parser = build_parser()
    argv = parser.parse_args()

    import torch

    from models.model_registry import Model, Strategy
    from environments.var_voltage_control.voltage_control_env import VoltageControl
    from utilities.config_utils import load_alg_config
    from utilities.graph_utils import build_topology_fallback_agent_adj
    from utilities.util import convert
    from utilities.tester import PGTester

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
    env_config_dict["q_weight"] = argv.qweight
    env_config_dict["episode_limit"] = 480

    if argv.date_emb:
        env_config_dict["state_space"].append("date")

    default_config_dict = load_yaml(REPO_ROOT / "args" / "default.yaml")
    default_config_dict["max_steps"] = 480

    alg_config_dict, _ = load_alg_config(REPO_ROOT, argv.alg, argv.alg_config)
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
    alg_config_dict["cuda"] = bool(alg_config_dict.get("cuda", False) and torch.cuda.is_available())

    env = VoltageControl(env_config_dict)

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

    if argv.date_emb:
        alg_config_dict["agent_type"] = "rnn_with_date"
        alg_config_dict["use_date"] = True

    args = convert(alg_config_dict)

    save_root = resolve_path(argv.save_path)
    load_path = save_root / log_name / "model.pt"

    model = Model[argv.alg]
    strategy = Strategy[argv.alg]

    if args.target:
        target_net = model(args)
        behaviour_net = model(args, target_net)
    else:
        behaviour_net = model(args)

    device = torch.device("cuda" if args.cuda else "cpu")
    checkpoint = torch.load(load_path, map_location=device)
    behaviour_net.load_state_dict(checkpoint["model_state_dict"])

    print(f"{args}\n")
    # test_one_step(behaviour_net, env)
    if strategy == "pg":
        test = PGTester(args, behaviour_net, env, argv.render)
    elif strategy == "q":
        raise NotImplementedError("This needs to be implemented.")
    else:
        raise RuntimeError("Please input the correct strategy, e.g. pg or q.")

    record_dir = REPO_ROOT / "test_record"
    record_dir.mkdir(parents=True, exist_ok=True)

    if argv.test_mode == "single":
        record = test.run(argv.test_day, 23, 2)
        output_path = record_dir / f"test_record_{log_name}_day{argv.test_day}.pickle"
        with open(output_path, "wb") as file:
            pickle.dump(record, file, pickle.HIGHEST_PROTOCOL)
    elif argv.test_mode == "batch":
        record = test.batch_run(100)
        output_path = record_dir / f"test_record_{log_name}_{argv.test_mode}.pickle"
        with open(output_path, "wb") as file:
            pickle.dump(record, file, pickle.HIGHEST_PROTOCOL)
    elif argv.test_mode == "test_data":
        import pandas as pd

        dataframe = pd.read_csv(REPO_ROOT / "test_data.csv")
        record = test.test_data_run(dataframe)
        output_path = record_dir / f"test_record_{log_name}_{argv.test_mode}.pickle"
        with open(output_path, "wb") as file:
            pickle.dump(record, file, pickle.HIGHEST_PROTOCOL)
    else:
        raise ValueError(f"Unsupported test mode: {argv.test_mode}")


if __name__ == "__main__":
    main()
