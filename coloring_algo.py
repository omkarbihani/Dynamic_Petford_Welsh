import numpy as np
import random
from colored_graph import ColoredGraph
from collections import defaultdict, deque
import warnings
import networkx as nx
import logging
import sys
import os


COLORING_FUNCTIONS = {}

def register_coloring_function(name):
    """
    Decorator to register a coloring function into the global COLORING_FUNCTIONS dictionary.

    Args:
        name (str): The name to register the function under.

    Returns:
        function: The decorated function.
    """

    def decorator(fn):
        COLORING_FUNCTIONS[name] = fn
        return fn
    return decorator


class VerboseMixin:
    """
    Mixin class providing logging functionality with adjustable verbosity levels.

    Attributes:
        logger (logging.Logger): Logger instance for the class.
    """

    def __init__(self, verbose = 0):
        """
        Initialize the mixin with a logger.

        Args:
            verbose (int, optional): Verbosity level. Defaults to 0.
                0 = WARNING, 1 = INFO, >=2 = DEBUG.
        """

        self.logger = logging.getLogger(f"{type(self).__name__}")
        self.set_verbose(verbose)
    
    def set_verbose(self, verbose: int):
        """
        Set the verbosity level of the logger.

        Args:
            verbose (int): Verbosity level (0 = WARNING, 1 = INFO, >=2 = DEBUG).
        """
        
        level = logging.WARNING
        if verbose == 1:
            level = logging.INFO
        elif verbose >= 2:
            level = logging.DEBUG

        handler_exists = any(isinstance(h, logging.StreamHandler) for h in self.logger.handlers)
        if not handler_exists:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter('%(name)s: %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.propagate = False

        self.logger.setLevel(level)

    def _context(self, back=1):
        """
        Get caller context information for debugging.

        Args:
            back (int, optional): How many frames to go back. Defaults to 1.

        Returns:
            str: A string with filename, line number, and function name.
        """

        frame = sys._getframe(back + 1)
        return f'{os.path.basename(frame.f_code.co_filename)}, {frame.f_lineno}, {frame.f_code.co_name}()'

    def log_info(self, message=''):
        """Log an info-level message."""
        self.logger.info(f'{message}')

    def log_debug(self, message=''):
        """Log a debug-level message with caller context."""
        self.logger.debug(f'{self._context(1)}: {message}')



class Petford_Welsh_coloring(VerboseMixin):
    """
    Implementation of the Petford-Welsh coloring heuristic.

    This algorithm tries to find a valid k-coloring of a graph
    by iteratively recoloring bad vertices.
    """

    def __init__(self, graph: ColoredGraph, k: int, iterations=None, base=4, alpha=0, spoil=0.0,
                 init_color_function=None, init_color_args=None, init_color_kwargs=None, verbose=0):
        """
        Initialize the Petford-Welsh coloring algorithm.

        Args:
            graph (ColoredGraph): The input graph.
            k (int): Number of colors.
            iterations (int, optional): Max number of iterations. Defaults to 50*|V|.
            base (float, optional): Base for weight calculation. Defaults to 4.
            alpha (float, optional): Weighting factor. Defaults to 0.
            spoil (float, optional): Probability of selecting weakly bad vertices. Defaults to 0.0.
            init_color_function (str | callable, optional): Initialization function. Defaults to None.
            init_color_args (list, optional): Args for init function. Defaults to None.
            init_color_kwargs (dict, optional): Kwargs for init function. Defaults to None.
            verbose (int, optional): Verbosity level. Defaults to 0.
        """

        super().__init__(verbose)

        self.graph = graph.copy()
        self.k = k
        self.iterations = iterations or 50 * len(self.graph.node_attrs)
        self.base = base
        self.alpha = alpha
        self.spoil = spoil

        self.available_colors = np.array(range(1, self.k+1))
        self.init_color_args = init_color_args or []
        self.init_color_kwargs = init_color_kwargs or {}

        if isinstance(init_color_function, str):
            if init_color_function not in COLORING_FUNCTIONS:
                raise ValueError(f"Unknown init_color_function: {init_color_function}")
            self.init_color_function = lambda: COLORING_FUNCTIONS[init_color_function](self.graph, *self.init_color_args, **self.init_color_kwargs)
                                                                                       
        elif callable(init_color_function):
            self.init_color_function = lambda: init_color_function(self.graph, *self.init_color_args, **self.init_color_kwargs)
        else:
            self.init_color_function = self.initialize_colors



    def initialize_colors(self):
        """Randomly assign colors in [1, k] to all nodes."""
        for node in self.graph.node_attrs:
            self.graph.set_color(node, random.randint(1, self.k))

    def choose_color_for_node(self, node_id, weighted=False) -> int:
        """
        Choose a new color for a given node based on neighborhood statistics.

        Args:
            node_id: Node identifier.
            weighted (bool, optional): Whether to use weighted probabilities. Defaults to False.

        Returns:
            int: The chosen color.
        """

        nbh_color_counts = self.graph.neighborhood_color_counts(node_id)
        color_scores = np.array([nbh_color_counts.get(c, 0) for c in self.available_colors])

        if weighted:
            power = color_scores + self.alpha*self.available_colors
        else:
            power = color_scores

        weights = float(self.base) ** (-1*power)
        return random.choices(list(self.available_colors), weights=weights, k=1)[0]
    

    def _update_counts_after_color_change(self, node_id, old_color, new_color, was_bad, neighbors_bad_status_before):
        """
        Update internal counters after a node changes color.

        Args:
            node_id (hashable): Node identifier.
            old_color (int): Previous color.
            new_color (int): New color.
            was_bad (bool): Whether node was bad before.
            neighbors_bad_status_before (dict): Neighbor badness status before change.
        """

        self._color_counts[old_color] -= 1
        self._color_counts[new_color] += 1

        now_bad = self.graph.is_bad_vertex(node_id)

        if was_bad:
            self._bad_color_counts[old_color] = max(0, self._bad_color_counts[old_color] - 1)
            self._bad_vertices.remove(node_id)
        if now_bad:
            self._bad_color_counts[new_color] += 1
            self._bad_vertices.append(node_id)

        for neighbor, neighbor_was_bad in neighbors_bad_status_before.items():
            neighbor_now_bad = self.graph.is_bad_vertex(neighbor)
            color = self.graph.get_color(neighbor)

            if neighbor_was_bad and not neighbor_now_bad:
                self._bad_color_counts[color] = max(0, self._bad_color_counts[color] - 1)
                self._bad_vertices.remove(neighbor)
            elif not neighbor_was_bad and neighbor_now_bad:
                self._bad_color_counts[color] += 1
                self._bad_vertices.append(neighbor)



    def process_node(self, node_id, weighted=False):
        """Recolor a node and update counts."""

        old_color = self.graph.get_color(node_id)
        was_bad = self.graph.is_bad_vertex(node_id)

        neighbors_bad_status_before = {neighbor: self.graph.is_bad_vertex(neighbor) for neighbor in self.graph.adjacency[node_id]}

        new_color = self.choose_color_for_node(node_id, weighted=weighted)

        if old_color == new_color:
            return 
        
        self.graph.set_color(node_id, new_color)
        self._update_counts_after_color_change(node_id, old_color, new_color, was_bad, neighbors_bad_status_before)


    def select_node(self):
        """Select a bad vertex uniformly at random."""

        return random.choice(self._bad_vertices)


    def run_iteration(self, weighted=False):
        """Perform a single iteration: select and process a node."""

        node_id = self.select_node()
        self.process_node(node_id, weighted=weighted)


    # def _track_best_independent_set(self):
    #     """
    #     Track the best independent set size achieved so far.
    #     Updates max_independent_set_size and best_independent_set_colors.
    #     """

    #     current_size = max(
    #         (self._color_counts[c] - self._bad_color_counts.get(c, 0)) 
    #         for c in self._color_counts
    #         if self._color_counts[c] > 0
    #     )
        
    #     if current_size > self.max_independent_set_size:
    #         self.max_independent_set_size = current_size
    #         self.best_independent_set_colors = self.graph.get_coloring()


    def _update_state(self):
        """Update history of bad vertices count."""

        self.bad_vertices_history.append(len(self._bad_vertices))

    
    def _log_progress(self, i):
        """Log progress at iteration i."""

        self.log_info(f"iter = {i}  #bvs = {len(self._bad_vertices)}")
        # self.log_info(f"iter = {i}, best independent set size = {self.max_independent_set_size}")

    def _initialize_run(self):
        """Initialize algorithm state before iterations."""

        self.bad_vertices_history = []

        self.init_color_function()
        init_colors = self.graph.colors()
        if len(init_colors) > self.k:
            warnings.warn(f"Initial number of colors are {len(init_colors)} which is more than provided k = {self.k}")
        self._bad_vertices = self.graph.bad_vertices()
        self._update_state()

        self.log_info(f"Initialized colors to all nodes, with num colors = {len(init_colors)}")
        self.log_info(f"Number of bad vertices = {len(self._bad_vertices)}")

        self.res_graph = None
        # self.best_independent_set_colors = None
        # self.max_independent_set_size = -1

        self._color_counts = defaultdict(int, self.graph.color_counts())
        self._bad_color_counts = defaultdict(int, self.graph.count_bad_vertices_color())

        # self._track_best_independent_set()

    def run(self):
        """
        Run the Petford-Welsh algorithm until a valid coloring is found or iterations are exhausted.
        Stores result in self.res_graph if found.
        """

        self._initialize_run()

        self._iter = 0
        while self._iter < self.iterations:
            if self.graph.is_valid_coloring():
                self.res_graph = self.graph.copy()
                print(f"Valid coloring found in {self._iter} iter")
                break
            self.run_iteration(weighted=False)
            self._update_state()
            # self._track_best_independent_set()
            self._iter += 1
            if (self._iter%100 == 0):
                self._log_progress(self._iter)



class Dynamic_k_coloring(VerboseMixin):
    """
    Dynamic k-coloring algorithm.

    Attempts to minimize the number of colors used dynamically,
    """

    def __init__(self, graph: ColoredGraph, iterations=None, base=4, alpha=0, spoil=0.0,
                 init_color_function=None, init_color_args=None, init_color_kwargs=None, verbose=0):
        """
        Initialize the dynamic k-coloring algorithm.

        Args:
            graph (ColoredGraph): The input graph.
            iterations (int, optional): Max number of iterations. Defaults to 50*V.
            base (optional): Base for weight calculation. Defaults to 4.
            alpha (float, optional): Weighting factor. Defaults to 0.
            spoil (float, optional): Probability of selecting weakly bad vertices. Defaults to 0.0.
            init_color_function (str | callable, optional): Initialization function. Defaults to None.
            init_color_args (list, optional): Args for init function. Defaults to None.
            init_color_kwargs (dict, optional): Kwargs for init function. Defaults to None.
            verbose (int, optional): Verbosity level. Defaults to 0.
        """

        super().__init__(verbose)

        self.graph = graph.copy()
        # self.independent_set_graph = graph.copy()

        self.iterations = iterations or 50 * len(self.graph.node_attrs)
        self.base = base
        self.alpha = alpha
        self.spoil = spoil
        self.max_color = 2
        self.switch = 1

        self.init_color_args = init_color_args or []
        self.init_color_kwargs = init_color_kwargs or {}

        self.k = None

        if isinstance(init_color_function, str):
            if init_color_function not in COLORING_FUNCTIONS:
                raise ValueError(f"Unknown init_color_function: {init_color_function}")
            self.init_color_function = lambda: COLORING_FUNCTIONS[init_color_function](self.graph, *self.init_color_args, **self.init_color_kwargs)
                                                                                       
        elif callable(init_color_function):
            self.init_color_function = lambda: init_color_function(self.graph, *self.init_color_args, **self.init_color_kwargs)
        else:
            self.init_color_function = self.initialize_colors


    def initialize_colors(self):
        """Randomly assign colors from {1, 2} to all nodes."""

        for node in self.graph.node_attrs:
            self.graph.set_color(node, random.randint(1, 2))


    def choose_color_for_node(self, node_id, weighted=False) -> int:
        """
        Choose a color for a node, possibly expanding the color set dynamically.

        Args:
            node_id (hashable): Node identifier.
            weighted (bool, optional): Whether to use weighted probabilities. Defaults to False.

        Returns:
            int: The chosen color.
        """

        nbh_color_counts = self.graph.neighborhood_color_counts(node_id)
        available_colors = np.array(range(1, self.max_color + 1 + self.switch))
        color_scores = np.array([nbh_color_counts.get(c, 0) for c in available_colors])

        self.log_debug(f"iter = {self._iter}, avai colors = {available_colors}")
        self.log_debug(f"color scores = {color_scores}")
        if weighted:
            power = color_scores + self.alpha*available_colors 
        else:
            power = color_scores

        weights = float(self.base) ** (-1*power) 
        return random.choices(list(available_colors), weights=weights, k=1)[0]
    
    
    def _update_counts_after_color_change(self, node_id, old_color, new_color, was_bad, neighbors_bad_status_before):
        """Update counters after recoloring a node."""

        self._color_counts[old_color] -= 1
        self._color_counts[new_color] += 1

        now_bad = self.graph.is_bad_vertex(node_id)

        if was_bad:
            self._bad_color_counts[old_color] = max(0, self._bad_color_counts[old_color] - 1)
            self._bad_vertices.remove(node_id)
        if now_bad:
            self._bad_color_counts[new_color] += 1
            self._bad_vertices.append(node_id)

        for neighbor, neighbor_was_bad in neighbors_bad_status_before.items():
            neighbor_now_bad = self.graph.is_bad_vertex(neighbor)
            color = self.graph.get_color(neighbor)

            if neighbor_was_bad and not neighbor_now_bad:
                self._bad_color_counts[color] = max(0, self._bad_color_counts[color] - 1)
                self._bad_vertices.remove(neighbor)
            elif not neighbor_was_bad and neighbor_now_bad:
                self._bad_color_counts[color] += 1
                self._bad_vertices.append(neighbor)


    def process_node(self, node_id, weighted=False):
        """Recolor a node and update internal counts."""

        old_color = self.graph.get_color(node_id)
        was_bad = self.graph.is_bad_vertex(node_id)

        neighbors_bad_status_before = {
            neighbor: self.graph.is_bad_vertex(neighbor) for neighbor in self.graph.adjacency[node_id]
        }

        new_color = self.choose_color_for_node(node_id, weighted=weighted)
        
        self.log_debug(f"node = {node_id}, old_color = {old_color} new_color = {new_color}")
        if new_color == old_color:
            return

        self.graph.set_color(node_id, new_color)
        self._update_counts_after_color_change(node_id, old_color, new_color, was_bad, neighbors_bad_status_before)


    def select_node(self):
        """
        Selects a vertex from weakly bad vertices if random number is less than spoil, 
        else selects a bad vertex uniformly at random.
        """

        if self._weakly_bad_vertices and random.random() <= self.spoil:
            return random.choice(self._weakly_bad_vertices)
        return random.choice(self._bad_vertices)


    def run_iteration(self, weighted=False):
        """Perform a single iteration: select and process a node."""

        node_id = self.select_node()
        self.process_node(node_id, weighted=weighted)


    def try_better(self, **kwargs):
        """
        Executes the try better phase: 
        valid coloring is stored in self.res_graph
        tries to color the graph with one color less.
        """

        if self.graph.is_valid_coloring():
            self._normalize_coloring()
            self.log_info(f" {'-'*10} Valid coloring found in {self.max_color} colors. {'-'*10}")
            self._log_progress(self._iter)
            self.log_info(f" {'-'*10} Now trying in {self.max_color-1} colors  {'-'*10}")
            self.res_graph = self.graph.copy()
            self.max_color = max(self.graph.colors()) - 1
            for vertex in self._weakly_bad_vertices:
                self.process_node(vertex, **kwargs)
        else:
            self.run_iteration(**kwargs)
    

    # def _track_best_independent_set(self):
    #     """
    #     Track the best independent set size achieved so far.
    #     Updates max_independent_set_size and best_independent_set_colors.
    #     """
    
    #     current_size = max(
    #         (self._color_counts[c] - self._bad_color_counts.get(c, 0)) 
    #         for c in self._color_counts
    #         if self._color_counts[c] > 0
    #     )
        
    #     if current_size > self.max_independent_set_size:
    #         self.max_independent_set_size = current_size
    #         self.best_independent_set_colors = self.graph.get_coloring()


    def _update_state(self):
        """Update history of bad vertices and weakly bad vertices count."""

        self._current_colors = self.graph.colors()
        self.max_color = max(self._current_colors) if self.k is None else self.k - 1
        self.used_colors_list.append(self.max_color)

        self._weakly_bad_vertices = self.graph.weakly_bad_vertices()
        self.bad_vertices_history.append(len(self._bad_vertices))

    
    def _log_progress(self, i):
        """Log progress at iteration i."""

        self.log_info(f"iter = {i}, #colors = {len(self._current_colors)}")
        self.log_info(f"iter = {i}  #bvs = {len(self._bad_vertices)}  #wbvs = {len(self._weakly_bad_vertices)} max color = {self.max_color}")
        # self.log_info(f"iter = {i}, best independent set size = {self.max_independent_set_size}")


    def _normalize_coloring(self):
        """
        Reorders the coloring such that max color is always equal to k.
        """

        old_colors = self.graph.colors()
        self.k = len(old_colors)
        self.max_color = self.k
        if old_colors == set(range(1, self.max_color+1)):
            return

        color_mapping = {old: new for new, old in enumerate(old_colors, start=1)}

        for node in self.graph.node_attrs:
            old_color = self.graph.get_color(node)
            new_color = color_mapping[old_color]
            self.graph.set_color(node, new_color)

        # Update counts as well
        self._color_counts = defaultdict(int, self.graph.color_counts())
        self._bad_color_counts = defaultdict(int, self.graph.count_bad_vertices_color())        


    def _initialize_run(self):
        """Initialize algorithm state before iterations."""

        self.used_colors_list = []
        self.bad_vertices_history = []

        self.init_color_function()
        self.log_info(f"Initialized colors to all nodes")
        self.log_info(f"intial_colors = {self.graph.colors()}")

        self._bad_vertices = self.graph.bad_vertices()
        self._update_state()

        self.res_graph = None
        # self.best_independent_set_colors = None
        # self.max_independent_set_size = -1

        self._color_counts = defaultdict(int, self.graph.color_counts())
        self._bad_color_counts = defaultdict(int, self.graph.count_bad_vertices_color())

        self.log_info(f"num bad vertices = {len(self._bad_vertices)}")
        self.log_info(f"color counts = {self._color_counts}, bad_counts = {self._bad_color_counts}")

        # self._track_best_independent_set()
        


    def run(self):
        """
        Run the Dynamic-Petford-Welsh algorithm until iterations are exhausted.
        Stores result in self.res_graph if found.
        """

        self._initialize_run()

        self._iter = 0
        while self._iter < self.iterations:
            if self.graph.is_valid_coloring():
                self._normalize_coloring()
                self.res_graph = self.graph.copy()
                self.switch = 0
                break

            self.run_iteration(weighted=False)
            self._update_state()
            # self._track_best_independent_set()
            self._iter += 1
            if (self._iter%100 == 0):
                self._log_progress(self._iter)

        while self._iter < self.iterations:
            self.try_better(weighted=True)
            self._update_state()
            # self._track_best_independent_set()
            self._iter += 1
            if (self._iter%100 == 0):
                self._log_progress(self._iter)

        # for node,color in self.best_independent_set_colors.items():
        #     self.independent_set_graph.set_color(node, color)


