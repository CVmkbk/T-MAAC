import argparse
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = argparse.ArgumentParser(description="Inspect the GAMARL critic graph.")
    parser.add_argument("--env", type=str, default="var_voltage_control")
    parser.add_argument("--scenario", type=str, default="case33_3min_final")
    parser.add_argument("--mode", type=str, default="distributed")
    parser.add_argument("--alg", type=str, default="icstransmaddpg")
    parser.add_argument("--alg-config", type=str, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--graph-samples", type=int, default=None)
    parser.add_argument("--save-path", type=str, default=None)
    return parser


def load_yaml(path):
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_scenario_env(env_name, scenario, mode):
    env_config_dict = load_yaml(REPO_ROOT / "args" / "env_args" / f"{env_name}.yaml")["env_args"]
    data_path = Path(env_config_dict["data_path"])
    if not data_path.is_absolute():
        data_path = (REPO_ROOT / data_path).resolve()
    env_config_dict["data_path"] = str(data_path.parent / scenario)
    env_config_dict["mode"] = mode
    if scenario == "case33_3min_final":
        env_config_dict["action_bias"] = 0.0
        env_config_dict["action_scale"] = 0.8
    elif scenario == "case141_3min_final":
        env_config_dict["action_bias"] = 0.0
        env_config_dict["action_scale"] = 0.6
    elif scenario == "case322_3min_final":
        env_config_dict["action_bias"] = 0.0
        env_config_dict["action_scale"] = 0.8
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")
    return env_config_dict


def edges_from_matrix(matrix, agent_buses):
    edges = []
    for i in range(len(agent_buses)):
        for j in range(i + 1, len(agent_buses)):
            if matrix[i, j] > 0:
                edges.append((int(agent_buses[i]) + 1, int(agent_buses[j]) + 1))
    return edges


def main():
    parser = build_parser()
    args = parser.parse_args()

    from environments.var_voltage_control.voltage_control_env import VoltageControl
    from utilities.config_utils import load_alg_config

    env_config_dict = resolve_scenario_env(args.env, args.scenario, args.mode)
    env = VoltageControl(env_config_dict)

    alg_config_dict, _ = load_alg_config(REPO_ROOT, args.alg, args.alg_config)
    if args.tau is not None:
        alg_config_dict["sensitivity_tau"] = args.tau
    if args.graph_samples is not None:
        alg_config_dict["critic_graph_num_samples"] = args.graph_samples

    graph = env.build_critic_graph(alg_config_dict, recompute=True)
    np.set_printoptions(precision=6, suppress=True)

    print("agent buses (1-based):", [int(bus) + 1 for bus in graph["agent_buses"]])
    print("sensitivity tau:", graph["sensitivity_tau"])
    print("graph source:", graph["critic_graph_source"])
    print("\nSensitivity matrix:")
    print(graph["sensitivity_matrix"])
    print("\nThreshold adjacency:")
    print(graph["threshold_adjacency"])
    print("\nAuxiliary edge mask:")
    print(graph["auxiliary_edge_mask"])
    print("\nFinal adjacency:")
    print(graph["adjacency"])
    print("\nElectrical distance matrix:")
    print(graph["electrical_distance_matrix"])

    threshold_edges = edges_from_matrix(graph["threshold_adjacency"], graph["agent_buses"])
    auxiliary_edges = edges_from_matrix(graph["auxiliary_edge_mask"], graph["agent_buses"])
    final_edges = edges_from_matrix(graph["adjacency"], graph["agent_buses"])
    print("\nThreshold edges (1-based buses):", threshold_edges)
    print("Auxiliary edges (1-based buses):", auxiliary_edges)
    print("Final edges (1-based buses):", final_edges)

    if args.save_path is not None:
        save_path = Path(args.save_path).expanduser()
        if not save_path.is_absolute():
            save_path = (Path.cwd() / save_path).resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            save_path,
            sensitivity_matrix=graph["sensitivity_matrix"],
            threshold_adjacency=graph["threshold_adjacency"],
            auxiliary_edge_mask=graph["auxiliary_edge_mask"],
            adjacency=graph["adjacency"],
            electrical_distance_matrix=graph["electrical_distance_matrix"],
            agent_buses=graph["agent_buses"],
        )
        print(f"\nSaved graph snapshot to: {save_path}")


if __name__ == "__main__":
    main()
