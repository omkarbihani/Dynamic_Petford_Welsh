from colored_graph import ColoredGraph 
from collections import defaultdict



def read_graph_file_coloring_instances(filename):
    """
    Reads the edgelist of the graphs in dimacs format and returns a ColoredGraph. 
    """
    
    edges = []
    num_nodes = num_edges = 0

    with open(filename, 'r') as file:
        for line in file:
            if line.startswith('c'):
                continue  # Skip comment lines
            elif line.startswith('p'):
                parts = line.strip().split()
                num_nodes = int(parts[2])
                num_edges = int(parts[3])
            elif line.startswith('e'):
                _, node1, node2 = line.strip().split()
                edges.append((int(node1), int(node2)))

    G = ColoredGraph(edges=edges)

    return G


def create_nested_defaultdict(n):
    """Creates a nested defaultdict"""

    if n <= 0:
        return {}
    return defaultdict(lambda: create_nested_defaultdict(n-1))

def default_to_regular(d):
    """Converts the nested defaultdic to regular dict"""

    if isinstance(d,defaultdict):
        d = {k: default_to_regular(v) for k,v in d.items()}
    return d

def regular_to_default(d, default_factory=None):
    """Converts regular dict to defaultdict"""

    if isinstance(d, dict):
        dd = defaultdict(default_factory)
        for k, v in d.items():
            dd[k] = regular_to_default(v, default_factory)
        return dd
    else:
        return d