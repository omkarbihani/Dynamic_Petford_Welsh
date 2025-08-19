import random
from colored_graph import ColoredGraph
from collections import deque
import networkx as nx
from coloring_algo import register_coloring_function


@register_coloring_function("greedy")
def greedy_coloring(graph: ColoredGraph):
    """ 
    Colors the graph with Netoworkx greedy algorithm.  
    """
    
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(graph.nodes())
    nx_graph.add_edges_from(graph.edges())
    coloring = nx.coloring.greedy_color(nx_graph, strategy='largest_first')
    for node, color in coloring.items():
        graph.set_color(node=node, color=color+1)


@register_coloring_function("expand")
def expand_coloring(graph: ColoredGraph, k=2):   
    """ 
    A local propagation-based coloring method that starts from a random node and 
    greedily colors neighbors using the least frequent color in their neighborhood with k colors.
    """
    
    while True:
        uncolored_nodes = graph.uncolored_vertices()
        if not uncolored_nodes:
            break
        
        start_node = random.choice(uncolored_nodes)
        graph.set_color(node=start_node, color=1)

        queue = deque()
        queue.extend(n for n in graph.adjacency[start_node] if graph.get_color(n) == 0)

        while queue:
            node = queue.popleft()
            if graph.get_color(node) != 0:
                continue

            nbh_color_counts = graph.neighborhood_color_counts(node)

            best_color = min(
                range(1, k+1),
                key=lambda c: (nbh_color_counts.get(c, 0), c)
            )

            graph.set_color(node=node, color=best_color)
            
            queue.extend([n for n in graph.adjacency[node] if graph.get_color(n) == 0 and n not in queue])
