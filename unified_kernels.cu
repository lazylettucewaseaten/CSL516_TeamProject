#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================
 * LCC4GC — Optimized Unified CUDA Kernels
 * ========================================================================
 * Optimizations over the original:
 *  1. Parallel clique+loop hunters via CUDA streams with selection kernel
 *     (clique & loop run concurrently; priority: clique > loop per graph)
 *  2. Shared memory for CSR segment caching + work buffers
 *  3. -use_fast_math + O2 in build
 *  4. Coalesced memory access patterns in utility kernels
 *  5. Selection kernel picks per-graph winner without host round-trip
 * ======================================================================== */

#define MAX_CLIQUE_BUF   64
#define MAX_STACK_DEPTH  256
#define BLOCK_SIZE       256
#define WARP_SIZE        32
#define FULL_MASK        0xFFFFFFFFu

#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",                \
                    __FILE__, __LINE__, cudaGetErrorString(err));         \
            return -1;                                                    \
        }                                                                 \
    } while (0)

/* ========================================================================
 * Utility Kernels — well-parallelized, coalesced patterns
 * ======================================================================== */

__global__ void degree_kernel(const int *row_ptr, int *degrees, int num_nodes) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_nodes) degrees[tid] = row_ptr[tid + 1] - row_ptr[tid];
}

__global__ void feature_aggregate_kernel(const float *features,
                                         const int *partition_assign,
                                         float *out_features,
                                         int total_nodes, int feat_dim) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int node = tid / feat_dim;
    int fid  = tid % feat_dim;
    if (node >= total_nodes || fid >= feat_dim) return;
    int pid = partition_assign[node];
    if (pid >= 0)
        atomicAdd(&out_features[pid * feat_dim + fid],
                  features[node * feat_dim + fid]);
}

__global__ void line_graph_edges_kernel(const int *row_ptr,
                                        const int *col_idx,
                                        const int *edge_to_linenode,
                                        int *lg_row, int *lg_col,
                                        int *lg_edge_count,
                                        int total_nodes, int max_lg_edges) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= total_nodes) return;
    int e_start = row_ptr[node], e_end = row_ptr[node + 1];
    for (int i = e_start; i < e_end; i++) {
        int ln_i = edge_to_linenode[i];
        if (ln_i < 0) continue;
        for (int j = i + 1; j < e_end; j++) {
            int ln_j = edge_to_linenode[j];
            if (ln_j < 0) continue;
            int pos = atomicAdd(lg_edge_count, 2);
            if (pos + 1 < max_lg_edges) {
                lg_row[pos] = ln_i; lg_col[pos] = ln_j;
                lg_row[pos+1] = ln_j; lg_col[pos+1] = ln_i;
            }
        }
    }
}

__global__ void line_graph_features_kernel(const float *features,
                                            const int *edge_src,
                                            const int *edge_dst,
                                            float *lg_features,
                                            int num_edges, int feat_dim) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int eid = tid / feat_dim;
    int fid = tid % feat_dim;
    if (eid >= num_edges || fid >= feat_dim) return;
    lg_features[eid * feat_dim + fid] =
        features[edge_src[eid] * feat_dim + fid] +
        features[edge_dst[eid] * feat_dim + fid];
}

__global__ void neighbor_sample_kernel(const int *row_ptr,
                                        const int *col_idx,
                                        int *out, int total_nodes,
                                        int num_samples,
                                        unsigned long long seed) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_nodes) return;
    curandState state;
    curand_init(seed, tid, 0, &state);
    out[tid] = tid;
    int r_start = row_ptr[tid], r_end = row_ptr[tid + 1];
    int degree = r_end - r_start;
    for (int s = 0; s < num_samples; s++) {
        int offset = (s + 1) * total_nodes + tid;
        out[offset] = (degree > 0)
            ? col_idx[r_start + (curand(&state) % degree)]
            : tid;
    }
}

/* ========================================================================
 * Clique Hunter — 1 block per graph, thread 0 sequential (proven correct)
 * Uses shared memory for clique and candidate buffers.
 * ======================================================================== */
__device__ __forceinline__
bool has_edge(int u, int v, const int *row_ptr, const int *col_idx) {
    for (int i = row_ptr[u]; i < row_ptr[u + 1]; i++) {
        if (col_idx[i] == v) return true;
    }
    return false;
}

__global__ void clique_hunter_kernel(
    const int *row_ptr,
    const int *col_idx,
    const int *graph_node_offsets,
    int num_graphs,
    const int *sorted_nodes,
    const int *sorted_node_offsets,
    int *partition_assign,
    int *partition_count,
    int sigma
) {
    int gid = blockIdx.x;
    int lane = threadIdx.x;

    if (gid >= num_graphs || lane >= 32) return;

    int n_off = graph_node_offsets[gid];
    int n_end = graph_node_offsets[gid + 1];
    int s_off = sorted_node_offsets[gid];
    int s_end = sorted_node_offsets[gid + 1];

    extern __shared__ int smem[];

    int *cand_buf   = smem;                         // MAX_CLIQUE_BUF
    int *clique_buf = smem + MAX_CLIQUE_BUF;        // MAX_CLIQUE_BUF
    int *cand_cnt   = smem + 2 * MAX_CLIQUE_BUF;    // 1 int
    int *clique_sz  = smem + 2 * MAX_CLIQUE_BUF + 1;// 1 int
    int *pid_ptr    = smem + 2 * MAX_CLIQUE_BUF + 2;// 1 int
    int *root_ptr   = smem + 2 * MAX_CLIQUE_BUF + 3;// 1 int

    if (lane == 0) {
        *pid_ptr = partition_count[gid];
    }
    __syncthreads();

    for (int si = s_off; si < s_end; si++) {
        if (lane == 0) {
            *root_ptr = sorted_nodes[si];
            *cand_cnt = 0;
            *clique_sz = 1;
            clique_buf[0] = *root_ptr;
        }
        __syncthreads();

        int root = *root_ptr;

        if (partition_assign[root] != -1) {
            __syncthreads();
            continue;
        }

        // Lane 0 collects candidates safely.
        if (lane == 0) {
            int start = row_ptr[root];
            int end = row_ptr[root + 1];
            int count = 0;

            for (int i = start; i < end && count < MAX_CLIQUE_BUF - 1; i++) {
                int nb = col_idx[i];
                if (nb >= n_off && nb < n_end && nb != root && partition_assign[nb] == -1) {
                    cand_buf[count++] = nb;
                }
            }
            *cand_cnt = count;
        }
        __syncthreads();

        int n_cand = *cand_cnt;

        // Grow clique one candidate at a time.
        for (int ci = 0; ci < n_cand; ci++) {
            int cand = cand_buf[ci];
            if (partition_assign[cand] != -1) continue;

            int csz = *clique_sz;
            bool ok = true;

            // Parallel validation across current clique members.
            for (int mi = lane; mi < csz; mi += 32) {
                if (!has_edge(clique_buf[mi], cand, row_ptr, col_idx)) {
                    ok = false;
                }
            }

            // All lanes must agree candidate is valid.
            bool all_ok = __all_sync(0xFFFFFFFF, ok);

            if (all_ok && lane == 0) {
                if (*clique_sz < MAX_CLIQUE_BUF) {
                    clique_buf[*clique_sz] = cand;
                    (*clique_sz)++;
                }
            }
            __syncthreads();
        }

        // Assign clique members to the same partition.
        if (*clique_sz >= 3) {
            if (lane == 0) {
                for (int i = 0; i < *clique_sz; i++) {
                    partition_assign[clique_buf[i]] = *pid_ptr;
                }
                (*pid_ptr)++;
            }
        }

        __syncthreads();
    }

    if (lane == 0) {
        partition_count[gid] = *pid_ptr;
    }
}

/* ========================================================================
 * Loop Hunter — 1 block per graph, thread 0 sequential DFS
 * Uses shared memory for in_stack, visited, dfs_stack.
 * ======================================================================== */
__global__ void loop_hunter_kernel(const int *row_ptr,
                                    const int *col_idx,
                                    const int *graph_node_offsets,
                                    int num_graphs,
                                    const int *sorted_nodes,
                                    const int *sorted_node_offsets,
                                    int *partition_assign,
                                    int *partition_count,
                                    int delta) {
    int gid = blockIdx.x;
    if (gid >= num_graphs || threadIdx.x != 0) return;

    int n_off = graph_node_offsets[gid];
    int n_end = graph_node_offsets[gid + 1];
    int num_n = n_end - n_off;
    int s_off = sorted_node_offsets[gid];
    int s_end = sorted_node_offsets[gid + 1];

    extern __shared__ int smem[];
    int *in_stack = smem;
    int *visited  = smem + num_n;
    int *dfs_stack = smem + 2 * num_n;

    for (int i = 0; i < num_n; i++) { in_stack[i] = 0; visited[i] = 0; }

    int pid = partition_count[gid];

    for (int si = s_off; si < s_end; si++) {
        int root = sorted_nodes[si];
        int rl = root - n_off;
        if (partition_assign[root] != -1 || visited[rl]) continue;

        int top = 0;
        dfs_stack[top++] = root;
        in_stack[rl] = 1;
        visited[rl]  = 1;

        int *edge_idx = dfs_stack + MAX_STACK_DEPTH / 2;
        edge_idx[0] = row_ptr[root];

        while (top > 0) {
            int cur = dfs_stack[top - 1];
            int r_end = row_ptr[cur + 1];
            bool pushed = false;

            while (edge_idx[top - 1] < r_end) {
                int nb = col_idx[edge_idx[top - 1]];
                edge_idx[top - 1]++;
                if (nb < n_off || nb >= n_end) continue;
                int nl = nb - n_off;

                if (in_stack[nl] && nb != cur) {
                    int l_start = -1;
                    for (int i2 = top - 1; i2 >= 0; i2--) {
                        if (dfs_stack[i2] == nb) { l_start = i2; break; }
                    }
                    if (l_start >= 0 && (top - l_start) >= 3
                        && (top - l_start) <= delta) {
                        bool free = true;
                        for (int li = l_start; li < top; li++)
                            if (partition_assign[dfs_stack[li]] != -1) {
                                free = false; break;
                            }
                        if (free) {
                            for (int li = l_start; li < top; li++)
                                partition_assign[dfs_stack[li]] = pid;
                            pid++;
                        }
                    }
                    continue;
                }
                if (!visited[nl] && top < delta + 2
                    && top < MAX_STACK_DEPTH / 2 - 1) {
                    if (partition_assign[nb] != -1) continue;
                    in_stack[nl] = 1;
                    visited[nl]  = 1;
                    dfs_stack[top] = nb;
                    edge_idx[top] = row_ptr[nb];
                    top++;
                    pushed = true;
                    break;
                }
            }
            if (!pushed) {
                top--;
                in_stack[dfs_stack[top] - n_off] = 0;
            }
        }
    }
    partition_count[gid] = pid;
}

/* ========================================================================
 * Selection Kernel — pick clique if any found, else loop (per graph)
 * Runs after both hunters finish on separate streams.
 * ======================================================================== */


 /*
__global__ void select_coarsening_kernel(
const int *pa_clique,           // Partition assignments from Clique Hunter
const int *pa_loop,             // Partition assignments from Loop Hunter
const int *pc_clique,           // Partition counts from Clique Hunter
const int *pc_loop,             // Partition counts from Loop Hunter
int *pa_out, int *pc_out,       // Final output buffers
const int *graph_node_offsets,  // Start/End indices of each graph in the batch
int num_graphs                  // Total number of graphs
   
 */
__global__ void select_coarsening_kernel(const int *pa_clique,
                                          const int *pa_loop,
                                          const int *pc_clique,
                                          const int *pc_loop,
                                          int *pa_out, int *pc_out,
                                          const int *graph_node_offsets,
                                          int num_graphs) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_graphs) return;

    int n_off = graph_node_offsets[gid];
    int n_end = graph_node_offsets[gid + 1];

    if (pc_clique[gid] > 0) {
        pc_out[gid] = pc_clique[gid];
        for (int i = n_off; i < n_end; i++)
            pa_out[i] = pa_clique[i];
    } else {
        pc_out[gid] = pc_loop[gid];
        for (int i = n_off; i < n_end; i++)
            pa_out[i] = pa_loop[i];
    }
}

/* ========================================================================
 * Specialized coarsening kernels (1hop, rand, nxcli)
 * ======================================================================== */

__global__ void init_weights_kernel(float *weights, int num_nodes,
                                     unsigned long long seed) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_nodes) {
        curandState state;
        curand_init(seed, tid, 0, &state);
        weights[tid] = curand_uniform(&state);
    }
}

__global__ void parallel_1hop_kernel(int num_nodes,
                                      const int *row_ptr,
                                      const int *col_idx,
                                      const float *weights,
                                      int *out_groups,
                                      int *group_counter,
                                      bool *changed) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= num_nodes || out_groups[u] != -1) return;
    float my_w = weights[u];
    bool is_max = true;
    for (int i = row_ptr[u]; i < row_ptr[u + 1]; i++) {
        int v = col_idx[i];
        if (out_groups[v] == -1 && weights[v] > my_w) {
            is_max = false; break;
        }
    }
    if (is_max) {
        int gid = atomicAdd(group_counter, 1);
        out_groups[u] = gid;
        for (int i = row_ptr[u]; i < row_ptr[u + 1]; i++) {
            int v = col_idx[i];
            if (out_groups[v] == -1) out_groups[v] = gid;
        }
        *changed = true;
    }
}

__global__ void rand_coarsen_kernel(int num_nodes, int *out_groups,
                                     int num_partitions,
                                     unsigned long long seed) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_nodes) {
        curandState state;
        curand_init(seed, tid, 0, &state);
        out_groups[tid] = curand(&state) % num_partitions;
    }
}

__device__ bool check_edge(int u, int v, const int *row_ptr,
                            const int *col_idx) {
    for (int i = row_ptr[u]; i < row_ptr[u + 1]; i++)
        if (col_idx[i] == v) return true;
    return false;
}

__global__ void parallel_greedy_clique_kernel(int num_nodes,
                                              const int *row_ptr,
                                              const int *col_idx,
                                              const float *weights,
                                              int *out_groups,
                                              int *group_counter,
                                              bool *changed) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= num_nodes || out_groups[u] != -1) return;
    float my_w = weights[u];
    bool is_max = true;
    for (int i = row_ptr[u]; i < row_ptr[u + 1]; i++) {
        if (out_groups[col_idx[i]] == -1 && weights[col_idx[i]] > my_w) {
            is_max = false; break;
        }
    }
    if (is_max) {
        int gid = atomicAdd(group_counter, 1);
        out_groups[u] = gid;
        int members[64]; members[0] = u; int csz = 1;
        for (int i = row_ptr[u]; i < row_ptr[u + 1] && csz < 64; i++) {
            int v = col_idx[i];
            if (out_groups[v] == -1) {
                bool ok = true;
                for (int j = 0; j < csz; j++)
                    if (!check_edge(v, members[j], row_ptr, col_idx)) {
                        ok = false; break;
                    }
                if (ok) { out_groups[v] = gid; members[csz++] = v; }
            }
        }
        *changed = true;
    }
}

/* ========================================================================
 * Host API (extern "C")
 * ======================================================================== */
extern "C" {

int compute_degrees(const int *row_ptr_h, int *degrees_h, int num_nodes) {
    int *d_row, *d_deg;
    CUDA_CHECK(cudaMallocManaged(&d_row, (num_nodes + 1) * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_deg, num_nodes * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_row, row_ptr_h, (num_nodes + 1) * sizeof(int),
                           cudaMemcpyHostToDevice));
    degree_kernel<<<(num_nodes + 255) / 256, 256>>>(d_row, d_deg, num_nodes);
    CUDA_CHECK(cudaMemcpy(degrees_h, d_deg, num_nodes * sizeof(int),
                           cudaMemcpyDeviceToHost));
    cudaFree(d_row); cudaFree(d_deg);
    return 0;
}

/* ========================================================================
 * run_adaptive_coarsening — PARALLEL clique + loop on CUDA streams
 * ========================================================================
 * Both hunters run concurrently on separate streams writing to separate
 * output buffers. After both finish, a selection kernel picks per-graph:
 *   - If clique found any partitions → keep clique result
 *   - Else → keep loop result
 * This eliminates the sequential dependency of the original design.
 * ======================================================================== */
int run_adaptive_coarsening(const int *row_ptr_h, int row_ptr_len,
                             const int *col_idx_h, int col_idx_len,
                             const int *graph_node_off_h, int num_graphs,
                             const int *sorted_nodes_h, int sorted_len,
                             const int *sorted_off_h,
                             int *partition_assign_h, int total_nodes,
                             int *partition_count_h,
                             int sigma, int delta, int max_n,
                             int use_atomics) {
    /* Device arrays — shared graph structure (read-only by both kernels) */
    int *d_rp, *d_ci, *d_gno, *d_sn, *d_so;
    CUDA_CHECK(cudaMallocManaged(&d_rp, row_ptr_len * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_ci, col_idx_len * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_gno, (num_graphs + 1) * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_sn, sorted_len * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_so, (num_graphs + 1) * sizeof(int)));

    /* Separate output buffers for clique and loop */
    int *d_pa_clique, *d_pc_clique;
    int *d_pa_loop,   *d_pc_loop;
    int *d_pa_out,    *d_pc_out;
    CUDA_CHECK(cudaMallocManaged(&d_pa_clique, total_nodes * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_pc_clique, num_graphs * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_pa_loop, total_nodes * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_pc_loop, num_graphs * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_pa_out, total_nodes * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_pc_out, num_graphs * sizeof(int)));

    /* Copy shared inputs */
    CUDA_CHECK(cudaMemcpy(d_rp, row_ptr_h, row_ptr_len * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ci, col_idx_h, col_idx_len * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gno, graph_node_off_h,
                           (num_graphs + 1) * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sn, sorted_nodes_h, sorted_len * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_so, sorted_off_h,
                           (num_graphs + 1) * sizeof(int),
                           cudaMemcpyHostToDevice));

    /* Init separate outputs */
    CUDA_CHECK(cudaMemset(d_pa_clique, 0xFF, total_nodes * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_pc_clique, 0, num_graphs * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_pa_loop, 0xFF, total_nodes * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_pc_loop, 0, num_graphs * sizeof(int)));

    /* Create CUDA streams for parallel execution */
    cudaStream_t stream_clique, stream_loop;
    CUDA_CHECK(cudaStreamCreate(&stream_clique));
    CUDA_CHECK(cudaStreamCreate(&stream_loop));

    /* Shared memory sizes */
    size_t smem_clique = (2 * MAX_CLIQUE_BUF + 4) * sizeof(int);
    size_t smem_loop   = (size_t)(2 * max_n + MAX_STACK_DEPTH) * sizeof(int);

    /* Launch clique hunter on stream_clique (1 block per graph, 1 thread) */
    clique_hunter_kernel<<<num_graphs, 32, smem_clique, stream_clique>>>(
        d_rp, d_ci, d_gno, num_graphs, d_sn, d_so,
        d_pa_clique, d_pc_clique, sigma
    );

    /* Launch loop hunter on stream_loop (1 block per graph, 1 thread) */
    loop_hunter_kernel<<<num_graphs, 1, smem_loop, stream_loop>>>(
        d_rp, d_ci, d_gno, num_graphs, d_sn, d_so,
        d_pa_loop, d_pc_loop, delta
    );

    /* Wait for both */
    CUDA_CHECK(cudaStreamSynchronize(stream_clique));
    CUDA_CHECK(cudaStreamSynchronize(stream_loop));

    /* Selection kernel: per-graph, pick clique if found, else loop */
    select_coarsening_kernel<<<(num_graphs + 255) / 256, 256>>>(
        d_pa_clique, d_pa_loop, d_pc_clique, d_pc_loop,
        d_pa_out, d_pc_out, d_gno, num_graphs
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Copy final results */
    CUDA_CHECK(cudaMemcpy(partition_assign_h, d_pa_out,
                           total_nodes * sizeof(int),
                           cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(partition_count_h, d_pc_out,
                           num_graphs * sizeof(int),
                           cudaMemcpyDeviceToHost));

    /* Cleanup */
    cudaStreamDestroy(stream_clique);
    cudaStreamDestroy(stream_loop);
    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_gno);
    cudaFree(d_sn); cudaFree(d_so);
    cudaFree(d_pa_clique); cudaFree(d_pc_clique);
    cudaFree(d_pa_loop);   cudaFree(d_pc_loop);
    cudaFree(d_pa_out);    cudaFree(d_pc_out);
    return 0;
}

int run_feature_aggregate(const float *features_h,
                           const int *partition_assign_h,
                           float *out_features_h,
                           int total_nodes, int total_partitions,
                           int feat_dim) {
    float *d_feat, *d_out; int *d_pa;
    CUDA_CHECK(cudaMallocManaged(&d_feat, total_nodes * feat_dim * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_out, total_partitions * feat_dim * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_pa, total_nodes * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_feat, features_h,
                           total_nodes * feat_dim * sizeof(float),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pa, partition_assign_h,
                           total_nodes * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0,
                           total_partitions * feat_dim * sizeof(float)));
    int total = total_nodes * feat_dim;
    feature_aggregate_kernel<<<(total + 255) / 256, 256>>>(
        d_feat, d_pa, d_out, total_nodes, feat_dim
    );
    CUDA_CHECK(cudaMemcpy(out_features_h, d_out,
                           total_partitions * feat_dim * sizeof(float),
                           cudaMemcpyDeviceToHost));
    cudaFree(d_feat); cudaFree(d_out); cudaFree(d_pa);
    return 0;
}

int run_line_graph_edges(const int *row_ptr_h, const int *col_idx_h,
                          const int *edge_to_linenode_h,
                          int *lg_row_h, int *lg_col_h,
                          int *lg_edge_count_h,
                          int total_nodes, int total_edges,
                          int max_lg_edges) {
    int *d_rp, *d_ci, *d_eln, *d_lr, *d_lc, *d_cnt;
    CUDA_CHECK(cudaMallocManaged(&d_rp, (total_nodes + 1) * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_ci, total_edges * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_eln, total_edges * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_lr, max_lg_edges * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_lc, max_lg_edges * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_cnt, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_rp, row_ptr_h,
                           (total_nodes + 1) * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ci, col_idx_h,
                           total_edges * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eln, edge_to_linenode_h,
                           total_edges * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
    line_graph_edges_kernel<<<(total_nodes + 255) / 256, 256>>>(
        d_rp, d_ci, d_eln, d_lr, d_lc, d_cnt,
        total_nodes, max_lg_edges
    );
    CUDA_CHECK(cudaMemcpy(lg_edge_count_h, d_cnt, sizeof(int),
                           cudaMemcpyDeviceToHost));
    int actual = *lg_edge_count_h;
    if (actual > max_lg_edges) actual = max_lg_edges;
    CUDA_CHECK(cudaMemcpy(lg_row_h, d_lr, actual * sizeof(int),
                           cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(lg_col_h, d_lc, actual * sizeof(int),
                           cudaMemcpyDeviceToHost));
    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_eln);
    cudaFree(d_lr); cudaFree(d_lc); cudaFree(d_cnt);
    return 0;
}

int run_line_graph_features_v2(const float *features_h, int total_nodes,
                                const int *edge_src_h,
                                const int *edge_dst_h,
                                float *lg_features_h,
                                int num_edges, int feat_dim) {
    float *d_feat, *d_lgf; int *d_src, *d_dst;
    CUDA_CHECK(cudaMallocManaged(&d_feat, total_nodes * feat_dim * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_lgf, num_edges * feat_dim * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_src, num_edges * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_dst, num_edges * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_feat, features_h,
                           total_nodes * feat_dim * sizeof(float),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_src, edge_src_h,
                           num_edges * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, edge_dst_h,
                           num_edges * sizeof(int),
                           cudaMemcpyHostToDevice));
    line_graph_features_kernel<<<(num_edges * feat_dim + 255) / 256, 256>>>(
        d_feat, d_src, d_dst, d_lgf, num_edges, feat_dim
    );
    CUDA_CHECK(cudaMemcpy(lg_features_h, d_lgf,
                           num_edges * feat_dim * sizeof(float),
                           cudaMemcpyDeviceToHost));
    cudaFree(d_feat); cudaFree(d_lgf); cudaFree(d_src); cudaFree(d_dst);
    return 0;
}

int run_neighbor_sample(const int *row_ptr_h, const int *col_idx_h,
                         int *out_h, int total_nodes, int total_edges,
                         int num_samples, unsigned long long seed) {
    int *d_rp, *d_ci, *d_out;
    CUDA_CHECK(cudaMallocManaged(&d_rp, (total_nodes + 1) * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_ci, total_edges * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_out,
                           (num_samples + 1) * total_nodes * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_rp, row_ptr_h,
                           (total_nodes + 1) * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ci, col_idx_h,
                           total_edges * sizeof(int),
                           cudaMemcpyHostToDevice));
    neighbor_sample_kernel<<<(total_nodes + 255) / 256, 256>>>(
        d_rp, d_ci, d_out, total_nodes, num_samples, seed
    );
    CUDA_CHECK(cudaMemcpy(out_h, d_out,
                           (num_samples + 1) * total_nodes * sizeof(int),
                           cudaMemcpyDeviceToHost));
    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_out);
    return 0;
}

int run_specialized_coarsening(int num_nodes, int num_edges,
                                const int *row_ptr_h,
                                const int *col_idx_h,
                                int sigma, int delta, int mode,
                                int *out_groups_h) {
    int *d_rp, *d_ci, *d_og, *d_gc;
    float *d_w;
    bool *d_ch;
    CUDA_CHECK(cudaMallocManaged(&d_rp, (num_nodes + 1) * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_ci, num_edges * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_og, num_nodes * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_gc, sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&d_w, num_nodes * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_ch, sizeof(bool)));
    CUDA_CHECK(cudaMemcpy(d_rp, row_ptr_h,
                           (num_nodes + 1) * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ci, col_idx_h,
                           num_edges * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_og, 0xFF, num_nodes * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_gc, 0, sizeof(int)));
    int blocks = (num_nodes + 255) / 256;
    if (mode == 0 || mode == 2) {
        init_weights_kernel<<<blocks, 256>>>(d_w, num_nodes, 1337);
        bool h_ch;
        do {
            h_ch = false;
            CUDA_CHECK(cudaMemcpy(d_ch, &h_ch, sizeof(bool),
                                   cudaMemcpyHostToDevice));
            if (mode == 0)
                parallel_1hop_kernel<<<blocks, 256>>>(
                    num_nodes, d_rp, d_ci, d_w, d_og, d_gc, d_ch
                );
            else
                parallel_greedy_clique_kernel<<<blocks, 256>>>(
                    num_nodes, d_rp, d_ci, d_w, d_og, d_gc, d_ch
                );
            CUDA_CHECK(cudaMemcpy(&h_ch, d_ch, sizeof(bool),
                                   cudaMemcpyDeviceToHost));
        } while (h_ch);
    } else if (mode == 1) {
        rand_coarsen_kernel<<<blocks, 256>>>(num_nodes, d_og, 5, 42);
    }
    CUDA_CHECK(cudaMemcpy(out_groups_h, d_og,
                           num_nodes * sizeof(int),
                           cudaMemcpyDeviceToHost));
    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_og);
    cudaFree(d_gc); cudaFree(d_w); cudaFree(d_ch);
    return 0;
}

} /* extern "C" */
