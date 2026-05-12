
import numpy as np
import torch
import time
from collections import defaultdict

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _build_adj_dict(num_nodes, edge_src, edge_dst):
    """Build adjacency dict from edge arrays."""
    adj = defaultdict(set)
    for s, d in zip(edge_src, edge_dst):
        adj[int(s)].add(int(d))
        adj[int(d)].add(int(s))
    return adj


def baseline_compute_degrees(row_ptr):
    """Compute degrees using PyTorch on GPU."""
    device = get_device()
    rp = torch.tensor(row_ptr, dtype=torch.long, device=device)
    degrees = rp[1:] - rp[:-1]
    return degrees.cpu().numpy().astype(np.int32)


def baseline_feature_aggregate(features, partition_assign,
                                total_nodes, total_partitions, feat_dim):
    """Feature aggregation using torch.scatter_add on GPU."""
    device = get_device()
    feat_t = torch.tensor(features, dtype=torch.float32, device=device)
    pa_t = torch.tensor(partition_assign, dtype=torch.long, device=device)
    out = torch.zeros(total_partitions, feat_dim, dtype=torch.float32, device=device)

    # Only aggregate assigned nodes
    mask = pa_t >= 0
    if mask.any():
        valid_pa = pa_t[mask]
        valid_feat = feat_t[mask]
        # Expand partition IDs to match feature dims
        idx = valid_pa.unsqueeze(1).expand(-1, feat_dim)
        out.scatter_add_(0, idx, valid_feat)

    return out.cpu().numpy()


def baseline_neighbor_sample(row_ptr, col_idx, total_nodes,
                              num_samples, seed=None):
    """Vectorized neighbor sampling using PyTorch on GPU."""
    if seed is not None:
        torch.manual_seed(seed)
    
    device = get_device()
    rp = torch.tensor(row_ptr, dtype=torch.long, device=device)
    ci = torch.tensor(col_idx, dtype=torch.long, device=device)
    
    degrees = rp[1:] - rp[:-1]
    out = torch.zeros(num_samples + 1, total_nodes, dtype=torch.long, device=device)
    out[0] = torch.arange(total_nodes, device=device)

    mask = degrees > 0
    if mask.any():
        valid_degrees = degrees[mask]
        # Generate random offsets for all valid nodes at once
        rand_offsets = (torch.rand(num_samples, mask.sum(), device=device) * valid_degrees).long()
        
        # Calculate global indices in the ci array
        # rp[:-1] ensures we only index the first total_nodes elements
        global_indices = rp[:-1][mask].unsqueeze(0) + rand_offsets
        
        # Fill the output tensor
        # We use a temp tensor to handle the gathering
        sampled_neighbors = ci[global_indices.flatten()].view(num_samples, -1)
        out[1:, mask] = sampled_neighbors
    
    # Handle degree-0 nodes: neighbors are the nodes themselves
    if (~mask).any():
        out[1:, ~mask] = out[0, ~mask].unsqueeze(0)

    return out.cpu().numpy().astype(np.int32)


def baseline_line_graph_features(features, total_nodes, edge_src, edge_dst,
                                  num_edges, feat_dim):
    """Line graph features using PyTorch indexing on GPU."""
    device = get_device()
    feat_t = torch.tensor(features, dtype=torch.float32, device=device)
    src_t = torch.tensor(edge_src, dtype=torch.long, device=device)
    dst_t = torch.tensor(edge_dst, dtype=torch.long, device=device)

    lg_feat = feat_t[src_t] + feat_t[dst_t]
    return lg_feat.cpu().numpy()


def baseline_build_line_graph_edges(num_nodes, edge_src, edge_dst):
    """
    Build line graph adjacency using PyTorch sparse matrix multiplication on GPU.
    Line graph nodes i and j are connected if they share a vertex in the original graph.
    """
    device = get_device()
    num_edges = len(edge_src)
    if num_edges == 0:
        return []

    # 1. Build incidence matrix A (nodes x edges)
    # A[v, e] = 1 if vertex v is an endpoint of edge e
    edge_idx = torch.arange(num_edges, device=device)
    node_indices = torch.cat([torch.tensor(edge_src, device=device, dtype=torch.long), 
                              torch.tensor(edge_dst, device=device, dtype=torch.long)])
    edge_indices = torch.cat([edge_idx, edge_idx])
    
    indices = torch.stack([node_indices, edge_indices])
    values = torch.ones(len(node_indices), device=device)
    
    A = torch.sparse_coo_tensor(indices, values, (num_nodes, num_edges), device=device)
    
    # 2. S = A.T @ A (edges x edges)
    # S[i, j] is the number of shared vertices between edge i and edge j.
    # S[i, j] == 1 means they share exactly one vertex (adjacent in line graph).
    # We use coalesce() to ensure indices are sorted for mask operations.
    S = torch.sparse.mm(A.t(), A).coalesce()
    
    S_indices = S.indices()
    S_values = S.values()
    
    # 3. Filter indices where i < j and they share 1 vertex
    mask = (S_indices[0] < S_indices[1]) & (S_values == 1)
    lg_src = S_indices[0][mask].cpu().numpy()
    lg_dst = S_indices[1][mask].cpu().numpy()
    
    return list(zip(lg_src, lg_dst))


import networkx as nx
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

def _process_graph_parallel(args_bundle):
    """
    Worker function for parallel graph processing (CPU-based).
    NetworkX does not support GPU.
    """
    edges, num_nodes, n_off, cmp_type = args_bundle
    
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edges)
    
    groups = []
    
    if cmp_type == "nxcli":
        try:
            cliques = list(nx.find_cliques(G))
            groups = cliques
        except Exception:
            groups = []
    
    elif cmp_type == "nxcyc":
        try:
            # Simple cycle basis finding
            cycles = nx.cycle_basis(G)
            groups = cycles
        except Exception:
            groups = []
    else:
        pass
        
    local_assign = np.full(num_nodes, -1, dtype=np.int32)
    vis_temp = set()
    pid = 0
    
    # Sort groups by size (largest first)
    groups.sort(key=len, reverse=True)

    for loop in groups:
        if not loop: continue
        valid_nodes = [n for n in loop if n not in vis_temp]
        if len(valid_nodes) >= 3:
            for node in valid_nodes:
                local_assign[node] = pid
                vis_temp.add(node)
            pid += 1
            
    # Singletons
    for node in range(num_nodes):
        if local_assign[node] == -1:
            local_assign[node] = pid
            pid += 1

    return n_off, local_assign, pid

def baseline_adaptive_coarsening(graphs, node_offsets, total_nodes,
                                  num_graphs, cmp_type="nxcli"):
    """
    Baseline coarsening using parallelized CPU functions (NetworkX).
    NOTE: Finding cliques/cycles is inherently difficult for standard PyTorch.
    """
    partition_assign = np.full(total_nodes, -1, dtype=np.int32)
    partition_count = np.zeros(num_graphs, dtype=np.int32)

    work_items = []
    for gi, g in enumerate(graphs):
        n_off = node_offsets[gi]
        n_end = node_offsets[gi + 1]
        num_n = n_end - n_off
        work_items.append((g.edges, num_n, n_off, cmp_type))

    num_workers = max(1, multiprocessing.cpu_count() - 1)
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(_process_graph_parallel, work_items))
        
    for gi, (n_off, local_assign, pid) in enumerate(results):
        num_n = len(local_assign)
        partition_assign[n_off:n_off + num_n] = local_assign
        partition_count[gi] = pid

    return partition_assign, partition_count


def baseline_coarsen(graphs, cmp_type="clique", sigma=1, delta=6):
    """
    Full baseline coarsening pipeline.
    """
    from util import MyGraph

    num_graphs = len(graphs)
    node_offsets = [0]
    for g in graphs:
        node_offsets.append(node_offsets[-1] + g.num_nodes)
    total_nodes = node_offsets[-1]

    partition_assign, partition_count = baseline_adaptive_coarsening(
        graphs, node_offsets, total_nodes, num_graphs, cmp_type=cmp_type
    )

    coarsened = []
    for gi in range(num_graphs):
        g = graphs[gi]
        n_off = node_offsets[gi]
        num_parts = int(partition_count[gi])

        local_assign = partition_assign[n_off:n_off + g.num_nodes]
        total_parts = num_parts # Already includes singletons from _process_graph_parallel
        
        feat_dim = g.feature_nodes.shape[1]

        # Feature aggregation via PyTorch on GPU
        new_features = baseline_feature_aggregate(
            g.feature_nodes, local_assign,
            g.num_nodes, total_parts, feat_dim
        )

        edge_set = set()
        for u, v in g.edges:
            pu, pv = local_assign[u], local_assign[v]
            if pu != pv:
                edge_set.add((min(pu, pv), max(pu, pv)))
        new_edges = list(edge_set)

        new_labels = [0] * total_parts
        if g.label_nodes is not None:
            for n in range(g.num_nodes):
                new_labels[local_assign[n]] = g.label_nodes[n]

        coarsened.append(MyGraph(
            num_nodes=total_parts,
            edges=new_edges,
            label=g.label,
            label_nodes=new_labels,
            feature_nodes=new_features
        ))
    return coarsened