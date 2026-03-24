import numpy as np
import pandapower.topology as top


def _find(parent, node):
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def _union(parent, left, right):
    left_root = _find(parent, left)
    right_root = _find(parent, right)
    if left_root == right_root:
        return False
    parent[right_root] = left_root
    return True


def build_sensitivity_graph(sensitivity_matrix, electrical_distance_matrix, tau):
    sensitivity = np.asarray(sensitivity_matrix, dtype=np.float32)
    electrical_distance = np.asarray(electrical_distance_matrix, dtype=np.float32)
    if sensitivity.shape[0] != sensitivity.shape[1]:
        raise ValueError(f"sensitivity_matrix must be square, got {sensitivity.shape}")
    if electrical_distance.shape != sensitivity.shape:
        raise ValueError(
            "electrical_distance_matrix must have the same shape as sensitivity_matrix, "
            f"got {electrical_distance.shape} vs {sensitivity.shape}"
        )

    num_agents = sensitivity.shape[0]
    threshold_adj = (sensitivity >= tau) | (sensitivity.T >= tau)
    threshold_adj = threshold_adj.astype(np.float32)
    np.fill_diagonal(threshold_adj, 1.0)

    adjacency = threshold_adj.copy()
    auxiliary_mask = np.zeros_like(adjacency, dtype=np.float32)
    parent = list(range(num_agents))

    for i in range(num_agents):
        for j in range(i + 1, num_agents):
            if adjacency[i, j] > 0:
                _union(parent, i, j)

    candidate_edges = []
    for i in range(num_agents):
        for j in range(i + 1, num_agents):
            if np.isfinite(electrical_distance[i, j]):
                candidate_edges.append((float(electrical_distance[i, j]), i, j))
    candidate_edges.sort(key=lambda item: item[0])

    for _, i, j in candidate_edges:
        if _union(parent, i, j):
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0
            if threshold_adj[i, j] == 0:
                auxiliary_mask[i, j] = 1.0
                auxiliary_mask[j, i] = 1.0

    return {
        "adjacency": adjacency.astype(np.float32),
        "threshold_adjacency": threshold_adj.astype(np.float32),
        "auxiliary_edge_mask": auxiliary_mask.astype(np.float32),
    }


def build_topology_fallback_agent_adj(env):
    net = env.base_powergrid
    agent_buses = net.sgen["bus"].sort_index().to_numpy(copy=True)
    agent_num = len(agent_buses)
    if agent_num == 1:
        return np.ones((1, 1), dtype=np.float32)

    distances = np.full((agent_num, agent_num), np.inf, dtype=np.float32)
    for i, start_bus in enumerate(agent_buses):
        dist_to_bus = top.calc_distance_to_bus(net, start_bus, weight=None)
        for j, end_bus in enumerate(agent_buses):
            if end_bus in dist_to_bus.index:
                distances[i, j] = float(dist_to_bus.loc[end_bus])

    if not np.isfinite(distances[np.triu_indices(agent_num, k=1)]).any():
        return np.ones((agent_num, agent_num), dtype=np.float32)

    adjacency = np.eye(agent_num, dtype=np.float32)
    hop_threshold = getattr(env.args, "dis_threshold", None)
    if hop_threshold is not None:
        adjacency[(distances <= hop_threshold) & np.isfinite(distances)] = 1.0

    parent = list(range(agent_num))
    for i in range(agent_num):
        for j in range(i + 1, agent_num):
            if adjacency[i, j] > 0:
                _union(parent, i, j)

    candidate_edges = []
    for i in range(agent_num):
        for j in range(i + 1, agent_num):
            if np.isfinite(distances[i, j]):
                candidate_edges.append((distances[i, j], i, j))
    candidate_edges.sort(key=lambda edge: edge[0])

    for _, i, j in candidate_edges:
        if _union(parent, i, j):
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0

    return adjacency.astype(np.float32)
