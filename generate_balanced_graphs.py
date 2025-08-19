import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random
import os

def generate_k_partite_balanced_graph(n_per_k: int, k: int, p: float):
    """
    Generate a balanced k-partite graph with no isolated vertices.
    
    Parameters:
    - n_per_k: number of nodes per partition
    - k: number of partitions
    - p: probability of edge between nodes of different partitions
    """
    assert n_per_k > 0 and k > 0, "n and k must be positive integers"
    assert 0 <= p <= 1, "Edge probability p must be between 0 and 1"

    G = nx.Graph()
    total_nodes = n_per_k * k
    partitions = []

    # Create partitions and add nodes to the graph
    for i in range(k):
        part_nodes = list(range(i * n_per_k + 1, (i + 1) * n_per_k + 1))
        partitions.append(part_nodes)
        G.add_nodes_from(part_nodes)

    # Add inter-partition edges with probability p
    for i in range(k):
        for j in range(i + 1, k):
            for u in partitions[i]:
                for v in partitions[j]:
                    if random.random() < p:
                        G.add_edge(u, v)

    # Ensure no isolated vertices
    for node in G.nodes():
        if G.degree(node) == 0:
            # Randomly connect to a node from a different partition (adjusted for 1-based labels).
            part_index = (node-1) // n_per_k
            other_parts = [idx for idx in range(k) if idx != part_index]
            target_part = random.choice(other_parts)
            target_node = random.choice(partitions[target_part])
            G.add_edge(node, target_node)

    return G

def save_graph_to_file(G: nx.Graph, n: int, k: int, p: float, filepath: str):
    """
    Save the graph to a file in the dimacs format.
    """
    m = G.number_of_edges()
    degrees = dict(G.degree())
    nonisolated = sum(1 for d in degrees.values() if d > 0)
    max_degree = max(degrees.values()) if degrees else 0
    min_degree = min(degrees.values()) if degrees else 0
    avg_degree = sum(degrees.values()) / n if n > 0 else 0
    density = nx.density(G)

    with open(filepath, 'w') as f:
        f.write(f"c FILE: {filepath}\n")
        f.write(f"c\n")
        f.write(f"c DESCRIPTION: Random balanced graph, {n} nodes,\n")
        f.write(f"c              partitions {k}\n")
        f.write(f"c              edge probability {p}\n")
        f.write(f"c\n")
        f.write(f"c G({n},{k},{p}) graph\n")
        f.write(f"c number of vertices : {n}\n")
        f.write(f"c max number of edges: {n*(n-1)//2}\n")
        f.write(f"c edge probability   : {p}\n")
        f.write(f"c\n")
        f.write(f"c           Graph Stats\n")
        f.write(f"c number of vertices  : {n}\n")
        f.write(f"c nonisolated vertices: {nonisolated}\n")
        f.write(f"c number of edges     : {m}\n")
        f.write(f"c edge density        : {density:.4f}\n")
        f.write(f"c max degree          : {max_degree}\n")
        f.write(f"c avg degree          : {avg_degree:.2f}\n")
        f.write(f"c min degree          : {min_degree}\n")
        f.write(f"c\n")
        f.write(f"p col {n} {m}\n")

        for u, v in G.edges():
            f.write(f"e {u} {v}\n")


if __name__=='__main__':

    n_per_k = 20     # total nodes
    ks = [3, 5, 7]
    ps = [0.1, 0.25, 0.5, 0.75]
    output_dir = "balanced_graphs"
    os.makedirs(output_dir, exist_ok=True)
    num_instances = 5

    for k in ks:
        n = int(n_per_k*k)
        for p in ps:
            for i in range(1, num_instances+1):
                G = generate_k_partite_balanced_graph(n_per_k=n_per_k, k=k, p=p)
                filepath = f"{output_dir}/balanced_{n}_{k}_{int(p*100)}_{i}.col"
                save_graph_to_file(G, n, k, p, filepath)
