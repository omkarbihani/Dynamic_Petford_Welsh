# A Heuristic for Graph Coloring Based on the Ising Model

This project explores heuristic algorithms for graph coloring, inspired by the Ising model.  
It includes implementations of classical and Dynamic Petford–Welsh algorithms, utilities for generating balanced graphs, and experiments on DIMACS benchmark datasets.

---

## Project Structure

### Data Files and Folders
- **`true_chromatic_numbers.json`** – Contains the known chromatic number of DIMACS graphs  
- **`ub_chromatic_numbers.json`** – Contains the known upper bound on the chromatic number of DIMACS graphs  
- **`balanced_graphs/`** – Randomly generated *k*-partite graphs (each partition has 20 vertices)  
- **`dimacs_graphs/`** – DIMACS benchmark graph dataset  
- **`results_balanced_graphs/`** – Results of running the Dynamic *k*-coloring algorithm on balanced graphs  
- **`results_dimacs_graphs/`** – Results of running the Dynamic *k*-coloring algorithm on DIMACS graphs  
- **`Latex_tables/`** – LaTeX tables used in reporting  
- **`Figs/`** – Figures generated during analysis  

---

### Code Files
- **`utils.py`** – Utility functions  
- **`colored_graph.py`** – Custom graph data structure with coloring support  
- **`init_algo.py`** – Initial coloring methods:
  - `"None"` → *Random2* algorithm  
  - `"greedy"` → *Greedy* algorithm  
  - `"expand"` → *GreedyProp2* algorithm  
- **`coloring_algo.py`** – Petford–Welsh and Dynamic Petford–Welsh algorithms for graph coloring  
- **`generate_balanced_graphs.py`** – Generator for *k*-partite graphs  
- **`run_dynamic_PW.py`** – Script to run the Dynamic Petford–Welsh algorithm on DIMACS and balanced graphs  

---

### Analysis Files
- **`analysis_balanced_graphs.ipynb`** – Analysis of balanced graph experiments  
- **`analysis_dimacs_graphs.ipynb`** – Analysis of DIMACS graph experiments  
- **`for_convergence_figs.ipynb`** – To get Figures of convergence of the algorithm  


[![DOI](https://zenodo.org/badge/1040742792.svg)](https://doi.org/10.5281/zenodo.16924765)
