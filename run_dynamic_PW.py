import numpy as np
import os
import matplotlib.pyplot as plt

from colored_graph import ColoredGraph
from utils import read_graph_file_coloring_instances
from init_algo import greedy_coloring,expand_coloring
from coloring_algo import Dynamic_k_coloring, VerboseMixin
import json

from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
import pickle as pkl


class Find_k(VerboseMixin):
    def __init__(self,
                 graph: ColoredGraph,
                 iterations=5000,
                 base=4,
                 init_color_function=None,
                 init_color_args=None,
                 init_color_kwargs=None,
                 num_tries=10,
                 verbose=0,
                 **kwargs):
        
        super().__init__(verbose)
        self.graph = graph
        self.iterations = iterations
        self.base = base
        self.init_color_function = init_color_function
        self.init_color_args = init_color_args
        self.init_color_kwargs = init_color_kwargs
        self.num_tries = num_tries
        self.kwargs = kwargs
    
    def factory(self):
        algo = Dynamic_k_coloring(graph=self.graph,
                                  iterations=self.iterations,
                                  base=self.base,
                                  init_color_function=self.init_color_function,
                                  init_color_args=self.init_color_args,
                                  init_color_kwargs=self.init_color_kwargs,
                                  **self.kwargs)
        return algo
    
    def _single_try(self):
        algo = self.factory()
        algo.run()
        res_graph = algo.res_graph
        k_algo = len(res_graph.colors())

        bvs_history_array = np.array(algo.bad_vertices_history)
        used_colors_array = np.array(algo.used_colors_list) 
        iterations_where_zero_bvs = np.where(bvs_history_array==0)[0]
        iter_colors_at_zero_bvs = {i:used_colors_array[i] for i in iterations_where_zero_bvs}

        return {"res_graph": res_graph,
                "k_algo": k_algo,
                "iters_and_colors_at_zero_bv": iter_colors_at_zero_bvs}
    
    
    @staticmethod
    def refactor_stats(stats):
        """stats is a list of dict"""

        best_cols = []
        best_iters = []

        total_tries = len(stats)
        for stat in stats:
            b_iters, b_cols = list(stat.items())[-1]
            best_cols.append(b_cols)
            best_iters.append(b_iters)
        
        best_cols = np.array(best_cols)
        best_iters = np.array(best_iters)

        best_col = best_cols.min()
        iters_with_best_col = best_iters[np.where(best_cols==best_col)[0]]
        num_tries_best_col = len(iters_with_best_col)
        best_iter = iters_with_best_col.min()
        max_iter = iters_with_best_col.max()
        avg_iter = float(iters_with_best_col.mean())

        return {"best_col": best_col,
                "total_tries": total_tries,
                "num_tries_best_col": num_tries_best_col,
                "best_iter": best_iter,
                "max_iter": max_iter,
                "avg_iter": avg_iter}
    
    def get_best_result(self):
        self.best_g = None
        self.best_k = len(self.graph.nodes())
        stats = []

        with ProcessPoolExecutor() as executor:
            futures = [executor.submit(self._single_try) for _ in range(self.num_tries)]
            for future in as_completed(futures):
                res = future.result()
                res_g = res['res_graph']
                k_algo = res['k_algo']
                iter_colors_at_zero_bvs = res['iters_and_colors_at_zero_bv']
                # self.log_info(f"[Parallel] try result: k found = {k_algo}")
                if k_algo < self.best_k:
                    self.best_g = res_g
                    self.best_k = k_algo
                stats.append(iter_colors_at_zero_bvs)

                refactored_stats = self.refactor_stats(stats)
        
        return self.best_g, self.best_k, refactored_stats


if __name__ == '__main__':

    with open("true_chromatic_numbers.json",'r') as f:
        true_chromatic_numbers = json.load(f) 

    graphs_folder = "dimacs_graphs/until_400"      #"balanced_graphs"
    graphs = sorted(os.listdir(graphs_folder))
    main_results_folder = "results_dimacs_graphs"       #"results_balanced_graphs"

    num_tries = 10      #100
    verbose = 0
    iter_per_node = 50
    bases = [4,10,16,20]
    init_functions = [None,'greedy','expand']

    for init_fn in init_functions:

        results_folder = f"{main_results_folder}/{init_fn}"
        os.makedirs(results_folder,exist_ok=True)
        for base in bases:
            for graph in graphs:

                graph_name = graph.replace(".col", "")

                G = read_graph_file_coloring_instances(f"{graphs_folder}/{graph}")
                n = G.number_of_nodes()
                degrees = np.array(list(G.degrees().values()))
                print(f"Processing init_fn: {init_fn}, graph: {graph}, base: {base}. Props = {G}")
                iterations = iter_per_node*n
                executor = Find_k(graph=G,
                                iterations=iterations,
                                base=base,
                                init_color_function=init_fn,
                                init_color_args=None,
                                init_color_kwargs=None,
                                num_tries=num_tries,
                                verbose=verbose)

                best_g, best_k, stats = executor.get_best_result()
                true_k = true_chromatic_numbers.get(f"{graph_name}","Unknown")

                res = {"n":n,
                    "e":G.number_of_edges(),
                    "max_degree": degrees.max(),
                    "avg_degree": degrees.mean(),
                    "best_g":best_g,
                    "best_k":best_k,
                    "true_k":true_k,
                    "stats": stats}

                with open(f"{results_folder}/{graph}_base_{base}.pkl", 'wb') as f:
                    pkl.dump(res,f)



