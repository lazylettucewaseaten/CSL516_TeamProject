CSL516 - Parallelization of Programs
TOPIC : GPU Accelerated Loop And Clique Coarsening Algorithm for Graph Classification
Phase 1 Submission 

=================================================================================
Team Members : 
=================================================================================
Arpit Kumar	12340350	arpitk@iitbhilai.ac.in
Saurav Gupta	12341940	sauravg@iitbhilai.ac.in
Arpit Bhomia	12340340	arpitba@iitbhilai.ac.in
Ashish Ranjan	12340370	ashishr@iitbhilai.ac.in


=================================================================================
File Structure 
=================================================================================
main.py : The main entry point. Handles CLI arguments, triggers data loading, and orchestrates the training/evaluation loop.
util.py : The primary logic hub. Contains the load_data function, the cuda_coarsen high-level logic, and the hybrid CPU GPU Line Graph Conversion.
cuda_wrapper.py : The Ctypes Bridge. Maps Python arrays (NumPy) to C++ pointers and manages the memory transfers between CPU and GPU (VRAM).
model.py : Implementation of the cmpx Graph Transformer architecture taken from the original authors.
train.py / evaluate.py: Standard scripts for training epochs and performing 10-fold cross-validation taken from the original authors.

CUDA Kernels (.cu files)
unified_kernels.cu: The mainn kernel file. It contains:
   run_adaptive_coarsening: The main CMPX Loop/Clique algorithm.
   run_specialized_coarsening:  1-hop, random, and nxcli  kernels.
   feature_aggregate_kernel: gpu based parallel summation of node features.
   neighbor_sample_kernel: high speed neighbor sampling for transformers.
   line_graph_kernels: parallell topology and feature construction for edge views.
   

Makefile : Compilation script for nvcc. Defaults to building the unified_kernels.cu.
dataset/ : Contains TUDataset benchmarks (PROTEINS, PTC, IMDB, etc.) in a consolidated adjacency list format.
requirements.txt : for the python library versionn needed by this code 


Installation & Compilation
=================================================================================
Requirements
=================================================================================
Ensure you have the following installed:
Python 3.10+
CUDA Toolkit (Build cuda_11.5.r11.5/compiler.30672275_0)
pip install -r requirements.txt

=================================================================================
 Compilation
=================================================================================
Compile the Unified CUDA library before running the project:
```bash
make clean
make
```
=================================================================================
INFO :
=================================================================================
This project implements a  parallelized GPU accelerated graph preprocessing pipeline for Loop and Clique Coarsening (LCC) and Line Graph Conversion (lgc), as described in Phase 1 of the proposal.

Features :
unified cuda Library : A single, high-performance library (liblcc_kernels.so) containing four coarsening algorithms: CMPX, 1-Hop, Random, and Greedy Clique.
preprocessing: gpu accelerated feature aggregation and neighbor sampling, eliminating Python bottlenecks during training.
batched CSR Support : Pre-processing of entire graph batches into a single Compressed Sparse Row (CSR) structure for massive GPU throughput.
hybrid LCC : Resolves the Structural xor flaw by capturing both Loops and Cliques simultaneously in parallel.


=================================================================================
Running with Main LCC4GC (CMPX)
=================================================================================

1-Hop Baseline
This is used for comparing effectiveness against standard neighbor-based pooling.
```bash
python main.py --node_cmp 1 --cmp_type 1hop --dataset PROTEINS
```

Enabling Line Graph (LGC)
To add the Edge-View to your model, add the --edge_info 1 flag:
```bash
python main.py --node_cmp 1 --edge_info 1 --cmp_type cmpx --dataset PROTEINS
```
by default the epochs are 50  u can chagne it via --epochs param


=================================================================================
Evaluation Metrics
Node Coarsening Ratio: Calculated as Avg Coarsened Nodes / Avg Original Nodes.
Preprocessing Speed: Reported in the console after data loading.
Classification Accuracy: Reported after 10-fold cross-validation.
=================================================================================

Usage GuideLines : 
Preferably make a virtual environment for these python files
Make files does not generate theh virtual environment its for compiling the files for cuda only with the necessary params.





