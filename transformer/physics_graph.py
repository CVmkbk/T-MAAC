import numpy as np
import torch as th


class PhysicsGraphBuilder(object):
    @staticmethod
    def _to_numpy(matrix):
        if matrix is None:
            return None
        if isinstance(matrix, th.Tensor):
            matrix = matrix.detach().cpu().numpy()
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("Physics graph matrices must be 2D.")
        return matrix

    @staticmethod
    def normalize_matrix(matrix, zero_diagonal=False):
        matrix = PhysicsGraphBuilder._to_numpy(matrix)
        if matrix is None:
            return None
        matrix = np.abs(matrix).astype(np.float32)
        if zero_diagonal:
            np.fill_diagonal(matrix, 0.0)
        max_value = float(matrix.max()) if matrix.size > 0 else 0.0
        if max_value > 0.0:
            matrix = matrix / max_value
        return matrix

    @staticmethod
    def _connected_components(adjacency):
        size = adjacency.shape[0]
        visited = np.zeros(size, dtype=bool)
        components = []
        for node in range(size):
            if visited[node]:
                continue
            stack = [node]
            visited[node] = True
            component = []
            while stack:
                current = stack.pop()
                component.append(current)
                neighbors = np.where(adjacency[current] > 0)[0]
                for neighbor in neighbors:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        stack.append(neighbor)
            components.append(component)
        return components

    @staticmethod
    def _connect_with_support(adjacency, support):
        if support is None:
            return adjacency, np.zeros_like(adjacency, dtype=np.float32)

        support = np.asarray(support, dtype=np.float32)
        support = support.copy()
        np.fill_diagonal(support, 0.0)
        auxiliary_edges = np.zeros_like(adjacency, dtype=np.float32)
        components = PhysicsGraphBuilder._connected_components(adjacency)
        if len(components) <= 1:
            return adjacency, auxiliary_edges

        merged = list(components[0])
        for component in components[1:]:
            best_pair = None
            best_score = -np.inf
            for left in merged:
                for right in component:
                    score = support[left, right]
                    if score > best_score:
                        best_score = score
                        best_pair = (left, right)
            if best_pair is None:
                best_pair = (merged[0], component[0])
            left, right = best_pair
            adjacency[left, right] = 1.0
            adjacency[right, left] = 1.0
            auxiliary_edges[left, right] = 1.0
            auxiliary_edges[right, left] = 1.0
            merged.extend(component)
        return adjacency, auxiliary_edges

    @staticmethod
    def build_graph_components(
        sensitivity=None,
        topology=None,
        tau=0.0,
        auxiliary_edges=None,
        ensure_connectivity=True,
    ):
        sens_bias = PhysicsGraphBuilder.normalize_matrix(sensitivity, zero_diagonal=True)
        topo_bias = PhysicsGraphBuilder.normalize_matrix(topology, zero_diagonal=True)
        aux_edges = PhysicsGraphBuilder._to_numpy(auxiliary_edges)
        if aux_edges is not None:
            aux_edges = (aux_edges > 0).astype(np.float32)

        size = None
        for matrix in (sens_bias, topo_bias, aux_edges):
            if matrix is not None:
                size = matrix.shape[0]
                break
        if size is None:
            return dict(
                adjacency=None,
                mask=None,
                topo_bias=None,
                sens_bias=None,
                combined_bias=None,
                auxiliary_edges=None,
            )

        adjacency = np.zeros((size, size), dtype=np.float32)
        if sens_bias is not None:
            adjacency = np.maximum(adjacency, (sens_bias >= tau).astype(np.float32))
        if topo_bias is not None:
            adjacency = np.maximum(adjacency, (topo_bias > 0).astype(np.float32))
        if aux_edges is not None:
            adjacency = np.maximum(adjacency, aux_edges)
        np.fill_diagonal(adjacency, 1.0)

        generated_aux_edges = np.zeros_like(adjacency, dtype=np.float32)
        if ensure_connectivity:
            support = topo_bias if topo_bias is not None else sens_bias
            adjacency, generated_aux_edges = PhysicsGraphBuilder._connect_with_support(adjacency, support)

        if aux_edges is None:
            aux_edges = generated_aux_edges
        else:
            aux_edges = np.maximum(aux_edges, generated_aux_edges)

        mask = np.zeros_like(adjacency, dtype=np.float32)
        mask[adjacency <= 0] = -np.inf
        combined_bias = np.zeros_like(adjacency, dtype=np.float32)
        if topo_bias is not None:
            combined_bias = combined_bias + topo_bias
        if sens_bias is not None:
            combined_bias = combined_bias + sens_bias
        np.fill_diagonal(combined_bias, 0.0)

        return dict(
            adjacency=adjacency,
            mask=mask,
            topo_bias=topo_bias,
            sens_bias=sens_bias,
            combined_bias=combined_bias,
            auxiliary_edges=aux_edges,
        )
