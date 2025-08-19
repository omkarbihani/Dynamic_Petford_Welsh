import networkx as nx
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import random

class ColoredGraph:
    """
    A graph data structure that supports node coloring and validation of colorings.

    Attributes:
        adjacency (defaultdict[set]): Adjacency list representation of the graph.
        node_attrs (dict): Stores attributes (e.g., color) for each node.
    """

    def __init__(self, nodes=None, edges=None):
        """
        Initialize a ColoredGraph.

        Args:
            nodes (list, optional): Initial list of nodes to add.
            edges (list of tuples, optional): Initial list of edges (u, v) to add.
        """
        self.adjacency = defaultdict(set)
        self.node_attrs = dict()

        if nodes:
            for node in nodes:
                self.add_node(node)

        if edges:
            for u, v in edges:
                self.add_edge(u, v)

    def add_node(self, node):
        """Add a node to the graph with default color 0 if not already present."""
        if node not in self.node_attrs:
            self.node_attrs[node] = {'color': 0}

    def add_edge(self, u, v):
        """Add an undirected edge between nodes u and v, creating nodes if necessary."""
        self.add_node(u)
        self.add_node(v)
        self.adjacency[u].add(v)
        self.adjacency[v].add(u)

    def nodes(self):
        """Return an iterable of graph nodes."""
        return self.node_attrs.keys()

    def edges(self):
        """Return a set of unique edges in the graph."""
        seen = set()
        for u, neighbors in self.adjacency.items():
            for v in neighbors:
                if (v, u) not in seen:
                    seen.add((u, v))
        return seen

    def number_of_nodes(self):
        """Return the number of nodes in the graph."""
        return len(self.nodes())

    def number_of_edges(self):
        """Return the number of edges in the graph."""
        return len(self.edges())

    def number_of_colors(self):
        """Return the number of distinct colors currently used."""
        return len(self.colors())

    def degree(self, node):
        """Return the degree of a node."""
        return len(self.adjacency[node])

    def degrees(self):
        """Return a dictionary mapping each node to its degree."""
        return {node: self.degree(node) for node in self.nodes()}

    def __str__(self) -> str:
        """String representation of the graph with node and edge counts."""
        return f"Graph with {self.number_of_nodes()} nodes and {self.number_of_edges()} edges."
    
    def is_valid_coloring(self):
        """
        Check if the current coloring is valid.
        A coloring is valid if no adjacent nodes share the same color
        and no node is uncolored (color = 0).
        """
        for u in self.nodes():
            u_color = self.node_attrs[u]['color']
            if u_color == 0:
                return False
            for v in self.adjacency[u]:
                if self.node_attrs[v]['color'] == u_color:
                    return False
        return True

    def get_coloring(self):
        """Return a dictionary mapping nodes to their colors."""
        return {node: attrs['color'] for node, attrs in self.node_attrs.items()}

    def get_color(self, node):
        """Return the color assigned to a given node."""
        return self.node_attrs[node]['color']

    def colors(self):
        """Return the set of colors currently assigned in the graph."""
        return set(self.get_coloring().values())

    def uncolored_vertices(self):
        """Return a list of vertices with color 0 (uncolored)."""
        return self.get_vertices_of_color(0)

    def bad_vertices(self):
        """
        Return a list of "bad" vertices:
          - Nodes that are uncolored.
          - Nodes that share a color with an adjacent node.
        """
        bvs = set()
        for u in self.nodes():
            u_color = self.node_attrs[u]['color']
            if u_color == 0:
                bvs.add(u)
            for v in self.adjacency[u]:
                v_color = self.node_attrs[v]['color']
                if u_color != 0 and u_color == v_color:
                    bvs.update({u, v})
        return list(bvs)

    def is_bad_vertex(self, node):
        """Return True if the given node shares its color with any neighbor."""
        node_color = self.node_attrs[node]['color']
        return any(self.node_attrs[neighbor]['color'] == node_color for neighbor in self.adjacency[node])

    def count_bad_vertices(self):
        """Return the number of bad vertices."""
        return len(self.bad_vertices())

    def bad_vertices_of_color(self, color):
        """Return a list of bad vertices with the specified color."""
        return [node for node in self.bad_vertices() if self.node_attrs[node]['color'] == color]

    def count_bad_vertices_color(self):
        """Return a dictionary mapping colors to the count of bad vertices with that color."""
        return {color: len(self.bad_vertices_of_color(color)) for color in self.colors()}

    def get_vertices_of_color(self, color):
        """Return a list of vertices assigned the given color."""
        return [node for node in self.nodes() if self.node_attrs[node]['color'] == color]

    def count_vertices_of_color(self, color):
        """Return the number of vertices assigned the given color."""
        return len(self.get_vertices_of_color(color))

    def color_counts(self):
        """Return a dictionary mapping colors to the count of vertices with that color."""
        return {color: self.count_vertices_of_color(color) for color in self.colors()}

    def neighborhood_color_counts(self, node):
        """Return a dictionary counting the colors present in the neighborhood of a node."""
        neighbors = self.adjacency[node]
        color_counter = Counter(self.node_attrs[neighbor]['color'] for neighbor in neighbors)
        return dict(sorted(color_counter.items()))

    def weakly_bad_vertices(self):
        """
        Return vertices considered "weakly bad":
        nodes that are colored with the maximum color index used in the graph.
        """
        colors = self.colors()
        if not colors:
            return []
        max_color = max(colors)
        return self.get_vertices_of_color(max_color)

    def count_weakly_bad_vertices(self):
        """Return the number of weakly bad vertices."""
        return len(self.weakly_bad_vertices())

    def set_color(self, node, color):
        """Assign a given color to a node."""
        self.node_attrs[node]['color'] = color

    def copy(self):
        """Return a deep copy of the ColoredGraph object."""
        new_graph = ColoredGraph([], [])

        for node, attrs in self.node_attrs.items():
            new_graph.node_attrs[node] = attrs.copy()

        for node, neighbors in self.adjacency.items():
            new_graph.adjacency[node] = list(neighbors)

        return new_graph

    def visualize(self, title="Graph Coloring Result"):
        """
        Visualize the graph with matplotlib and networkx.

        Args:
            title (str, optional): Title of the plot. Defaults to "Graph Coloring Result".
        """
        G = nx.Graph()
        G.add_nodes_from(self.nodes())
        G.add_edges_from(self.edges())

        color_map = {
            0: 'lightgrey',  # Uncolored nodes
            1: 'red',
            2: 'blue',
            3: 'green',
            4: 'yellow',
            5: 'purple',
            6: 'orange',
            7: 'pink',
            8: 'brown',
            9: 'cyan',
            10: 'magenta'
        }

        used_colors = set(self.get_coloring().values())
        for i in range(11, max(used_colors) + 1):
            if i not in color_map:
                color_map[i] = f'#{random.randint(0, 0xFFFFFF):06x}'

        colors = [color_map[self.node_attrs[node]['color']] for node in self.nodes()]

        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(G, seed=5)
        nx.draw(G, pos, node_color=colors, node_size=500, with_labels=True, font_weight='bold')
        plt.title(title)
        plt.show()
