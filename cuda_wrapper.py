"""
cuda_wrapper.py — ctypes bridge to liblcc_kernels.so
=====================================================
Loads the compiled CUDA shared library and provides Pythonic functions
for graph coarsening, line graph construction, and neighbor sampling.

IMPORTANT: Because the system nvcc is CUDA 11.5 but the GPU driver
supports CUDA 13.1, we MUST pre-load PyTorch's bundled libcudart.so.12
and initialize the CUDA context through PyTorch before loading our
custom .so.  This ensures our library uses the driver-compatible runtime.
"""

import ctypes
import os
import sys
import glob
import numpy as np
from numpy.ctypeslib import ndpointer


_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "liblcc_kernels.so")

_lib = None


def _preload_cuda_runtime():
    
    try:
        import torch
        if torch.cuda.is_available():

            torch.cuda.init()
            _ = torch.zeros(1, device='cuda')
            return True
    except Exception as e:
        print(f"[WARN] PyTorch CUDA pre-init failed: {e}")


    try:
        site = os.path.dirname(os.path.dirname(np.__file__))
        patterns = [
            os.path.join(site, "nvidia", "cuda_runtime", "lib", "libcudart.so*"),
            os.path.join(site, "nvidia", "cuda_runtime", "lib", "libcudart.so.12*"),
        ]
        for pat in patterns:
            for path in sorted(glob.glob(pat)):
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                return True
    except Exception:
        pass
    return False


def _load_lib():
    global _lib
    if _lib is not None:
        return _lib
    if not os.path.exists(_LIB_PATH):
        print(f"[WARN] {_LIB_PATH} not found. "
              "Run 'make' to compile CUDA kernels. Using CPU fallback.")
        return None
    # Pre-load PyTorch CUDA runtime to init context
    _preload_cuda_runtime()
    try:
        _lib = ctypes.CDLL(_LIB_PATH)
        _setup_signatures(_lib)
    except Exception as e:
        print(f"[WARN] Failed to load {_LIB_PATH}: {e}. Using CPU fallback.")
        _lib = None
    return _lib


def _setup_signatures(lib):

    c_int_p = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    c_float_p = ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")

    # compute_degrees
    lib.compute_degrees.argtypes = [c_int_p, c_int_p, ctypes.c_int]
    lib.compute_degrees.restype = ctypes.c_int

    # run_adaptive_coarsening
    lib.run_adaptive_coarsening.argtypes = [
        c_int_p, ctypes.c_int,    # row_ptr, len
        c_int_p, ctypes.c_int,    # col_idx, len
        c_int_p, ctypes.c_int,    # graph_node_off, num_graphs
        c_int_p, ctypes.c_int,    # sorted_nodes, len
        c_int_p,                  # sorted_off
        c_int_p, ctypes.c_int,    # partition_assign, total_nodes
        c_int_p,                  # partition_count
        ctypes.c_int, ctypes.c_int, ctypes.c_int, # sigma, delta, max_nodes_per_graph
        ctypes.c_int,             # use_atomics
    ]
    lib.run_adaptive_coarsening.restype = ctypes.c_int

    # run_feature_aggregate
    lib.run_feature_aggregate.argtypes = [
        c_float_p, c_int_p, c_float_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.run_feature_aggregate.restype = ctypes.c_int

    # run_line_graph_edges
    lib.run_line_graph_edges.argtypes = [
        c_int_p, c_int_p, c_int_p,
        c_int_p, c_int_p, c_int_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.run_line_graph_edges.restype = ctypes.c_int

    # run_line_graph_features_v2
    lib.run_line_graph_features_v2.argtypes = [
        c_float_p, ctypes.c_int,
        c_int_p, c_int_p,
        c_float_p,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.run_line_graph_features_v2.restype = ctypes.c_int

    # run_neighbor_sample
    lib.run_neighbor_sample.argtypes = [
        c_int_p, c_int_p, c_int_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_ulonglong,
    ]
    lib.run_neighbor_sample.restype = ctypes.c_int

    # run_specialized_coarsening (for 1-hop, rand, nxcli)
    lib.run_specialized_coarsening.argtypes = [
        ctypes.c_int, ctypes.c_int,    # num_nodes, num_edges
        c_int_p, c_int_p,              # row_ptr, col_idx
        ctypes.c_int, ctypes.c_int,    # sigma, delta
        ctypes.c_int,                  # mode (0:1hop, 1:rand, 2:nxcli)
        c_int_p                        # out_groups
    ]
    lib.run_specialized_coarsening.restype = ctypes.c_int



def build_csr(num_nodes, edge_src, edge_dst):
    """Build CSR from directed edge arrays. Returns (row_ptr, col_idx)."""
    row_ptr = np.zeros(num_nodes + 1, dtype=np.int32)
    for s in edge_src:
        row_ptr[s + 1] += 1
    np.cumsum(row_ptr, out=row_ptr)

    col_idx = np.empty(len(edge_src), dtype=np.int32)
    counts = np.zeros(num_nodes, dtype=np.int32)
    for s, d in zip(edge_src, edge_dst):
        offset = row_ptr[s] + counts[s]
        col_idx[offset] = d
        counts[s] += 1
    return row_ptr, col_idx


def build_batched_csr(graphs):
    
    graph_node_offsets = [0]
    all_row_ptr_parts = [np.array([0], dtype=np.int32)]
    all_col_idx_parts = []
    node_offset = 0
    edge_offset = 0

    for num_n, esrc, edst in graphs:
        rp, ci = build_csr(num_n, esrc, edst)
        shifted_rp = rp[1:] + edge_offset
        all_row_ptr_parts.append(shifted_rp)
        all_col_idx_parts.append(ci + node_offset)
        node_offset += num_n
        edge_offset += len(ci)
        graph_node_offsets.append(node_offset)

    row_ptr = np.concatenate(all_row_ptr_parts).astype(np.int32)
    if all_col_idx_parts:
        col_idx = np.concatenate(all_col_idx_parts).astype(np.int32)
    else:
        col_idx = np.array([], dtype=np.int32)

    return row_ptr, col_idx, np.array(graph_node_offsets, dtype=np.int32)



def cuda_available():
    return _load_lib() is not None


def cuda_compute_degrees(row_ptr, num_nodes):

    lib = _load_lib()
    if lib is None:
        return np.diff(row_ptr)
    degrees = np.zeros(num_nodes, dtype=np.int32)
    rc = lib.compute_degrees(row_ptr, degrees, num_nodes)
    if rc != 0:
        return np.diff(row_ptr)
    return degrees


def cuda_adaptive_coarsening(row_ptr, col_idx, graph_node_offsets,
                               sorted_nodes, sorted_offsets,
                               total_nodes, num_graphs,
                               sigma=1, delta=6, max_nodes_per_graph=1024,
                               use_atomics=0):

    lib = _load_lib()
    partition_assign = np.full(total_nodes, -1, dtype=np.int32)
    partition_count = np.zeros(num_graphs, dtype=np.int32)

    if lib is None:
        return partition_assign, partition_count

    rc = lib.run_adaptive_coarsening(
        row_ptr, len(row_ptr),
        col_idx, len(col_idx),
        graph_node_offsets, num_graphs,
        sorted_nodes, len(sorted_nodes),
        sorted_offsets,
        partition_assign, total_nodes,
        partition_count,
        sigma, delta, max_nodes_per_graph,
        use_atomics
    )
    if rc != 0:
        partition_assign[:] = -1
        partition_count[:] = 0
    return partition_assign, partition_count


def cuda_feature_aggregate(features, partition_assign,
                           total_nodes, total_partitions, feat_dim):

    lib = _load_lib()
    out = np.zeros((total_partitions, feat_dim), dtype=np.float32)
    if lib is None:
        for n in range(total_nodes):
            pid = partition_assign[n]
            if pid >= 0:
                out[pid] += features[n]
        return out

    features_c = np.ascontiguousarray(features, dtype=np.float32)
    partition_assign_c = np.ascontiguousarray(partition_assign, dtype=np.int32)
    rc = lib.run_feature_aggregate(
        features_c, partition_assign_c, out,
        total_nodes, total_partitions, feat_dim
    )
    if rc != 0:
        out[:] = 0
        for n in range(total_nodes):
            pid = partition_assign[n]
            if pid >= 0:
                out[pid] += features[n]
    return out


def cuda_neighbor_sample(row_ptr, col_idx, total_nodes, total_edges,
                         num_samples, seed=None):

    lib = _load_lib()
    if seed is None:
        seed = np.random.randint(0, 2**62)

    out = np.zeros((num_samples + 1) * total_nodes, dtype=np.int32)

    if lib is None or total_nodes == 0 or total_edges == 0:
        return None  # signal CPU fallback

    rc = lib.run_neighbor_sample(
        row_ptr, col_idx, out,
        total_nodes, total_edges, num_samples, seed
    )
    if rc != 0:
        return None
    return out.reshape(num_samples + 1, total_nodes)


def cuda_run_specialized(num_nodes, num_edges, row_ptr, col_idx, sigma=3, delta=6, mode=0):

    lib = _load_lib()
    out_groups = np.full(num_nodes, -1, dtype=np.int32)
    if lib is None:
        return out_groups

    rc = lib.run_specialized_coarsening(
        num_nodes, num_edges, row_ptr, col_idx, sigma, delta, mode, out_groups
    )
    if rc != 0:
        out_groups[:] = -1
    return out_groups


def cuda_line_graph_features(features, total_nodes, edge_src, edge_dst,
                              num_edges, feat_dim):

    lib = _load_lib()
    lg_features = np.zeros((num_edges, feat_dim), dtype=np.float32)

    if lib is None:
        for i in range(num_edges):
            lg_features[i] = features[edge_src[i]] + features[edge_dst[i]]
        return lg_features

    features_c = np.ascontiguousarray(features, dtype=np.float32)
    edge_src_c = np.ascontiguousarray(edge_src, dtype=np.int32)
    edge_dst_c = np.ascontiguousarray(edge_dst, dtype=np.int32)

    rc = lib.run_line_graph_features_v2(
        features_c, total_nodes,
        edge_src_c, edge_dst_c,
        lg_features, num_edges, feat_dim
    )
    if rc != 0:
        for i in range(num_edges):
            lg_features[i] = features[edge_src[i]] + features[edge_dst[i]]
    return lg_features


def cuda_line_graph_edges(row_ptr, col_idx, edge_to_linenode,
                          total_nodes, total_directed_edges, max_lg_edges):

    lib = _load_lib()
    lg_row = np.zeros(max_lg_edges, dtype=np.int32)
    lg_col = np.zeros(max_lg_edges, dtype=np.int32)
    lg_count = np.zeros(1, dtype=np.int32)

    if lib is None:
        return None, None, 0

    e2ln_c = np.ascontiguousarray(edge_to_linenode, dtype=np.int32)
    rc = lib.run_line_graph_edges(
        row_ptr, col_idx, e2ln_c,
        lg_row, lg_col, lg_count,
        total_nodes, total_directed_edges, max_lg_edges
    )
    if rc != 0:
        return None, None, 0
    count = int(lg_count[0])
    return lg_row[:count], lg_col[:count], count
