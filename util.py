

import copy
import math
import os
import random
import time
import sys

import numpy as np
import torch
import torch.nn as nn

from collections import defaultdict
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

# Import the ctypes CUDA wrapper
from cuda_wrapper import (
    cuda_available,
    cuda_compute_degrees,
    cuda_adaptive_coarsening,
    cuda_feature_aggregate,
    cuda_neighbor_sample,
    cuda_line_graph_features,
    build_csr,
    build_batched_csr,
)

sys.setrecursionlimit(10000)

HAS_CUDA = cuda_available()
print(f"[LCC4GC] CUDA native kernels available: {HAS_CUDA}")

# Baseline mode flag — set from main.py via set_baseline()
USE_BASELINE = False

def set_baseline(val):
    global USE_BASELINE
    USE_BASELINE = val



class MyGraph:
    """Lightweight container for a single graph."""
    __slots__ = ['num_nodes', 'label', 'label_nodes',
                 'feature_nodes', 'sparse_A', 'edge_mat', 'edges']

    def __init__(self, num_nodes, edges, label, label_nodes=None,
                 feature_nodes=None):
        self.num_nodes = num_nodes
        self.label = label
        self.label_nodes = label_nodes
        self.feature_nodes = feature_nodes
        self.edges = edges  # list of (u,v) undirected, stored once per edge

        # Build sparse adjacency list
        self.sparse_A = [[] for _ in range(num_nodes)]
        for u, v in edges:
            self.sparse_A[u].append(v)
            self.sparse_A[v].append(u)
        for i in range(num_nodes):
            self.sparse_A[i] = list(set(self.sparse_A[i]))

        # edge_mat: 2 × num_directed_edges
        if edges:
            temp = [[u, v] for u, v in edges]
            temp.extend([[v, u] for u, v in edges])
            self.edge_mat = np.transpose(
                np.array(temp, dtype=np.int32), (1, 0))
        else:
            self.edge_mat = np.array([[], []], dtype=np.int32)

    @property
    def graph(self):
        """Compatibility alias."""
        return self

    def __len__(self):
        return self.num_nodes


#  losss fn

def cross_entropy(prediction, soft):
    logSoftMax = nn.LogSoftmax(dim=1)
    return torch.mean(torch.sum(-soft * logSoftMax(prediction), 1))


#  get abtch data

def get_batch_data(graphs, device, N):

    concat = np.concatenate([g.feature_nodes for g in graphs])
    concat_t = torch.from_numpy(concat).to(device)

    cum = [0]
    edge_rows = []
    edge_cols = []
    for i, g in enumerate(graphs):
        cum.append(cum[i] + g.num_nodes)
        if g.edge_mat.shape[1] > 0:
            edge_rows.append(g.edge_mat[0] + cum[i])
            edge_cols.append(g.edge_mat[1] + cum[i])

    total_nodes = cum[-1]

    # Graph pool sparse tensor
    indices = []
    vals = []
    for i, g in enumerate(graphs):
        for j in range(cum[i], cum[i + 1]):
            indices.append([i, j])
            vals.append(1.0)
    graph_pool = torch.sparse_coo_tensor(
        torch.LongTensor(indices).t(),
        torch.FloatTensor(vals),
        torch.Size([len(graphs), total_nodes])
    ).to(device)

    # Neighbor sampling
    if edge_rows:
        all_rows = np.concatenate(edge_rows).astype(np.int32)
        all_cols = np.concatenate(edge_cols).astype(np.int32)
    else:
        all_rows = np.array([], dtype=np.int32)
        all_cols = np.array([], dtype=np.int32)

    inputs = None
    if not USE_BASELINE and HAS_CUDA and total_nodes > 0 and len(all_rows) > 0:
        row_ptr, col_idx = build_csr(total_nodes, all_rows, all_cols)
        inputs = cuda_neighbor_sample(
            row_ptr, col_idx, total_nodes, len(col_idx), N
        )
    elif USE_BASELINE and total_nodes > 0:
        from baseline_kgc import baseline_neighbor_sample
        row_ptr, col_idx = build_csr(total_nodes, all_rows, all_cols)
        inputs = baseline_neighbor_sample(row_ptr, col_idx, total_nodes, N)

    if inputs is None:
        # CPU fallback
        sparse_A = {}
        for r, c in zip(all_rows, all_cols):
            sparse_A.setdefault(r, []).append(c)
        neighbors = []
        for node in range(total_nodes):
            if node in sparse_A and len(sparse_A[node]) > 0:
                sampled = list(np.random.choice(
                    sparse_A[node], N, replace=True))
                neighbors.append([node] + sampled)
            else:
                neighbors.append([node] * (N + 1))
        inputs = np.array(neighbors).T

    inputs_t = torch.from_numpy(inputs.copy()).long().to(device)
    labels = np.array([g.label for g in graphs])
    labels_t = torch.from_numpy(labels).to(device).long()
    return inputs_t, graph_pool, concat_t, labels_t

#in case the clique and loop  things doo not get GPU  idk why then do on CPU 
def _cpu_parse_group(sparse_A, degrees, num_nodes):

    order = sorted(range(num_nodes),
                   key=lambda x: degrees[x], reverse=True)
    visited = set()
    groups = []
    for root in order:
        if root in visited:
            continue
        cands = [n for n in sparse_A[root] if n not in visited]
        clique = [root]
        for c in cands:
            if c in visited:
                continue
            ok = all(c in sparse_A[m] for m in clique)
            if ok:
                clique.append(c)
        if len(clique) >= 3:
            groups.append(clique)
            visited.update(clique)
    return groups


def _cpu_find_loops(sparse_A, num_nodes, delta=6):

    loops = set()
    vis = set()

    def dfs(cur, stack, evis):
        stack.append(cur)
        vis.add(cur)
        for nb in sparse_A[cur]:
            edge = (min(cur, nb), max(cur, nb))
            if edge in evis:
                continue
            evis.add(edge)
            if nb in stack[-(delta + 1):-1]:
                idx = stack.index(nb)
                loop = tuple(sorted(stack[idx:]))
                if 3 <= len(loop) <= delta:
                    loops.add(loop)
                continue
            if nb not in vis:
                dfs(nb, stack, evis)
        stack.pop()

    for n in range(num_nodes):
        if n not in vis:
            try:
                dfs(n, [], set())
            except RecursionError:
                pass
    return [list(l) for l in loops]


#  cuda  coarsening LCC

def cuda_coarsen(graphs, sigma=1, delta=6, cmp_type="cmpx"):

    num_graphs = len(graphs)
    node_offsets = [0]
    for g in graphs:
        node_offsets.append(node_offsets[-1] + g.num_nodes)
    total_nodes = node_offsets[-1]

    if HAS_CUDA and num_graphs > 0:
        # Build batched CSR
        csr_inputs = []
        for g in graphs:
            esrc = g.edge_mat[0].tolist() if g.edge_mat.shape[1] > 0 else []
            edst = g.edge_mat[1].tolist() if g.edge_mat.shape[1] > 0 else []
            csr_inputs.append((
                g.num_nodes,
                np.array(esrc, dtype=np.int32),
                np.array(edst, dtype=np.int32)
            ))
        row_ptr, col_idx, graph_node_off = build_batched_csr(csr_inputs)

        if cmp_type == "cmpx":
            # degrees CUDA kernell
            degrees = cuda_compute_degrees(row_ptr, total_nodes)

            # sorted nodes
            sorted_list = []
            sorted_offsets = [0]
            for gi in range(num_graphs):
                n_off = node_offsets[gi]
                n_end = node_offsets[gi + 1]
                local_deg = degrees[n_off:n_end]
                order = np.argsort(-local_deg) + n_off
                sorted_list.append(order)
                sorted_offsets.append(sorted_offsets[-1] + len(order))
            sorted_nodes = np.concatenate(sorted_list).astype(np.int32)
            sorted_off = np.array(sorted_offsets, dtype=np.int32)

            # should we use the atomic thins or not
            avg_nodes = total_nodes / num_graphs
            use_atomics = 1 if avg_nodes >= 50 else 0

            # lcc
            max_n = max(g.num_nodes for g in graphs)
            partition_assign, partition_count = cuda_adaptive_coarsening(
                row_ptr, col_idx, graph_node_off,
                sorted_nodes, sorted_off,
                total_nodes, num_graphs, 
                sigma=sigma, delta=delta,
                max_nodes_per_graph=max_n,
                use_atomics=use_atomics
            )
        else:

            from cuda_wrapper import cuda_run_specialized
            

            mode_map = {"1hop": 0, "rand": 1, "nxcli": 2}
            mode = mode_map.get(cmp_type, 0) # default to 1hop if unknown

            partition_assign = cuda_run_specialized(
                total_nodes, len(col_idx), row_ptr, col_idx,
                sigma=sigma, delta=delta, mode=mode
            )
            #  partition counts per graph
            partition_count = np.zeros(num_graphs, dtype=np.int32)
            for gi in range(num_graphs):
                n_off = node_offsets[gi]
                n_end = node_offsets[gi + 1]
                local_p = partition_assign[n_off:n_end]
                unique_p = np.unique(local_p[local_p != -1])
                partition_count[gi] = len(unique_p)
    else:
        #  fallback
        partition_assign = np.full(total_nodes, -1, dtype=np.int32)
        partition_count = np.zeros(num_graphs, dtype=np.int32)

        for gi, g in enumerate(graphs):
            n_off = node_offsets[gi]
            degs = [len(g.sparse_A[n]) for n in range(g.num_nodes)]
            groups = _cpu_parse_group(g.sparse_A, degs, g.num_nodes)
            pid = 0
            for grp in groups:
                for node in grp:
                    partition_assign[n_off + node] = pid
                pid += 1
            if pid == 0:
                loops = _cpu_find_loops(g.sparse_A, g.num_nodes, delta)
                for loop in loops:
                    if all(partition_assign[n_off + n] == -1 for n in loop):
                        for n in loop:
                            partition_assign[n_off + n] = pid
                        pid += 1
            partition_count[gi] = pid

    # ---- Reconstruct coarsened graphs ----
    coarsened = []
    for gi in range(num_graphs):
        g = graphs[gi]
        n_off = node_offsets[gi]
        num_parts = int(partition_count[gi])

        # Re-map global IDs to local IDs (0, 1, 2...) for this specific graph
        # This is needed because 1hop/rand kernels return global IDs across the batch.
        raw_local = partition_assign[n_off:n_off + g.num_nodes]
        unique_ids = np.unique(raw_local[raw_local != -1])
        remap = {old_id: i for i, old_id in enumerate(unique_ids)}
        
        local_assign = np.full(g.num_nodes, -1, dtype=np.int32)
        for n in range(g.num_nodes):
            if raw_local[n] != -1:
                local_assign[n] = remap[raw_local[n]]

        # Singleton partitions for unassigned nodes
        pid = num_parts
        for n in range(g.num_nodes):
            if local_assign[n] == -1:
                local_assign[n] = pid
                pid += 1
        total_parts = pid
        feat_dim = g.feature_nodes.shape[1]

        # Aggregate features (GPU if available, else CPU)
        if HAS_CUDA and total_parts > 0:
            full_assign = np.full(g.num_nodes, -1, dtype=np.int32)
            full_assign[:] = local_assign
            new_features = cuda_feature_aggregate(
                g.feature_nodes, full_assign,
                g.num_nodes, total_parts, feat_dim
            )
        else:
            new_features = np.zeros((total_parts, feat_dim), dtype=np.float32)
            for n in range(g.num_nodes):
                new_features[local_assign[n]] += g.feature_nodes[n]

        # Build coarsened edges
        edge_set = set()
        for u, v in g.edges:
            pu, pv = local_assign[u], local_assign[v]
            if pu != pv:
                edge_set.add((min(pu, pv), max(pu, pv)))
        new_edges = list(edge_set)

        # Node labels
        new_labels = [0] * total_parts
        for n in range(g.num_nodes):
            if g.label_nodes is not None:
                new_labels[local_assign[n]] = g.label_nodes[n]

        coarsened.append(MyGraph(
            num_nodes=total_parts,
            edges=new_edges,
            label=g.label,
            label_nodes=new_labels,
            feature_nodes=new_features
        ))
    return coarsened


#LGC
def build_line_graph(graph):
    """
    Convert a graph to its line graph (edge → node).
    Uses GPU for feature computation when available.
    """
    undirected = list(set(
        (min(u, v), max(u, v)) for u, v in graph.edges
    ))
    if not undirected:
        return MyGraph(
            num_nodes=1, edges=[], label=graph.label,
            label_nodes=[0],
            feature_nodes=graph.feature_nodes[:1].copy()
        )

    num_lg = len(undirected)
    feat_dim = graph.feature_nodes.shape[1]

    # Build edge-to-linenode mapping & features
    edge_src = np.array([u for u, v in undirected], dtype=np.int32)
    edge_dst = np.array([v for u, v in undirected], dtype=np.int32)

    if USE_BASELINE:
        from baseline_kgc import baseline_line_graph_features, baseline_build_line_graph_edges
        lg_features = baseline_line_graph_features(
            graph.feature_nodes, graph.num_nodes,
            edge_src, edge_dst, num_lg, feat_dim
        )
        lg_edge_list = baseline_build_line_graph_edges(
            graph.num_nodes, edge_src, edge_dst
        )
        return MyGraph(
            num_nodes=num_lg,
            edges=lg_edge_list,
            label=graph.label,
            label_nodes=[0] * num_lg,
            feature_nodes=lg_features
        )
    elif HAS_CUDA:
        lg_features = cuda_line_graph_features(
            graph.feature_nodes, graph.num_nodes,
            edge_src, edge_dst, num_lg, feat_dim
        )
    else:
        lg_features = np.zeros((num_lg, feat_dim), dtype=np.float32)
        for i in range(num_lg):
            lg_features[i] = (graph.feature_nodes[edge_src[i]] +
                              graph.feature_nodes[edge_dst[i]])

    # Line graph adjacency: edges sharing an endpoint
    ep_map = defaultdict(list)
    for idx, (u, v) in enumerate(undirected):
        ep_map[u].append(idx)
        ep_map[v].append(idx)

    lg_edge_set = set()
    for _, incident in ep_map.items():
        for i in range(len(incident)):
            for j in range(i + 1, len(incident)):
                a, b = incident[i], incident[j]
                lg_edge_set.add((min(a, b), max(a, b)))

    return MyGraph(
        num_nodes=num_lg,
        edges=list(lg_edge_set),
        label=graph.label,
        label_nodes=[0] * num_lg,
        feature_nodes=lg_features
    )


#  data loading

def load_data(args, dataset, degree4label=False):

    print("Loading data: %s" % dataset)

    raw = []
    g2num = {}
    n2num = {}
    total_n = 0
    total_e = 0

    with open("./dataset/%s/%s.txt" % (dataset, dataset), 'r') as f:
        num_graph = int(f.readline().strip())
        for _ in tqdm(range(num_graph), desc="Reading graphs"):
            row = f.readline().strip().split()
            nn, lg = int(row[0]), int(row[1])
            total_n += nn

            if lg not in g2num:
                g2num[lg] = len(g2num)

            lnodes = []
            flist = []
            edges = []
            has_attr = False

            for node in range(nn):
                row = f.readline().strip().split()
                ln = int(row[0])
                ne = int(row[1])
                total_e += ne

                if ne + 2 != len(row):
                    has_attr = True
                    flist.append([float(x) for x in row[ne + 2:]])

                if ln not in n2num:
                    n2num[ln] = len(n2num)
                lnodes.append(n2num[ln])

                for k in range(2, 2 + ne):
                    nb = int(row[k])
                    if node < nb:
                        edges.append((node, nb))

            feat = np.array(flist, dtype=np.float32) if has_attr else None
            raw.append(MyGraph(nn, edges, g2num[lg], lnodes, feat))

    #  as label for homogeneous graphs
    if len(n2num) == 1 or degree4label:
        print("Using degree as node label")
        all_deg = set()
        for g in raw:
            for n in range(g.num_nodes):
                all_deg.add(len(g.sparse_A[n]))
        n2num = {x: i for i, x in enumerate(sorted(all_deg))}
        for g in raw:
            g.label_nodes = [n2num[len(g.sparse_A[n])]
                             for n in range(g.num_nodes)]

    #  1-hot features
    num_nl = len(n2num)
    for g in raw:
        if g.feature_nodes is None:
            feats = np.zeros((g.num_nodes, num_nl), dtype=np.float32)
            for i, lbl in enumerate(g.label_nodes):
                feats[i][lbl] = 1.0
            g.feature_nodes = feats

    avg_n = total_n / len(raw)
    avg_e = total_e / 2 / len(raw)
    print(f"  # graphs: {len(raw)}  classes: {len(g2num)}  "
          f"node labels: {num_nl}")
    print(f"  avg nodes: {avg_n:.1f}  avg edges: {avg_e:.1f}  "
          f"feat dim: {raw[0].feature_nodes.shape[1]}")

    origin = raw
    cmp_graphs = None
    lg_graphs = None

    # LCC
    if args.node_cmp == 1:
        origin = copy.deepcopy(raw)
        if USE_BASELINE:
            from baseline_kgc import baseline_coarsen
            print(f"\n=== BASELINE KGC ({args.cmp_type} mode) ===")
            t0 = time.time()
            cmp_graphs = baseline_coarsen(raw, cmp_type=args.cmp_type, sigma=1, delta=6)
            t1 = time.time()
        else:
            print("\n=== CUDA LCC (Loop & Clique Coarsening) ===")
            t0 = time.time()
            cmp_graphs = cuda_coarsen(raw, sigma=1, delta=6, cmp_type=args.cmp_type)
            t1 = time.time()
        avg_cn = np.mean([g.num_nodes for g in cmp_graphs])
        avg_ce = np.mean([len(g.edges) for g in cmp_graphs])
        print(f"  Done in {t1 - t0:.2f}s  avg nodes: {avg_cn:.1f}  "
              f"avg edges: {avg_ce:.1f}")

    # LGC
    if args.edge_info == 1 or args.edge_cmp == 1:
        if origin is raw:
            origin = copy.deepcopy(raw)
        src = cmp_graphs if cmp_graphs is not None else raw
        print("\n=== Line Graph Conversion (LGC) ===")
        t0 = time.time()
        lg_graphs = [build_line_graph(g) for g in tqdm(src, desc="LGC")]
        t1 = time.time()
        avg_ln = np.mean([g.num_nodes for g in lg_graphs])
        avg_le = np.mean([len(g.edges) for g in lg_graphs])
        print(f"  Done in {t1 - t0:.2f}s  avg nodes: {avg_ln:.1f}  "
              f"avg edges: {avg_le:.1f}")

    print(f"\n{dataset} loaded.\n")
    return origin, cmp_graphs, lg_graphs, len(g2num)


#usign deafult fold as 10  for this
def separate_data(graphs, folds=10):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    labels = [g.label for g in graphs]
    train_set, test_set = [], []
    for _, (train, test) in enumerate(skf.split(graphs, labels)):
        train_set.append(train)
        test_set.append(test)
    return train_set, test_set
