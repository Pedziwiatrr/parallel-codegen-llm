#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <cstring>

static const int NUM_THREADS = 16;
static const int PARALLEL_THRESHOLD = 2048;

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int N, M;
    std::cin >> N >> M;

    std::vector<int> deg(N, 0);
    std::vector<std::pair<int,int>> edges(M);
    for (int i = 0; i < M; i++) {
        int u, v; std::cin >> u >> v;
        edges[i] = {u, v};
        deg[u]++; deg[v]++;
    }
    std::vector<int> start(N+1, 0);
    for (int i = 0; i < N; i++) start[i+1] = start[i] + deg[i];
    std::vector<int> adj(2*M);
    {
        std::vector<int> pos(N, 0);
        for (auto& [u, v] : edges) {
            adj[start[u] + pos[u]++] = v;
            adj[start[v] + pos[v]++] = u;
        }
    }
    edges.clear(); deg.clear();

    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    if (N == 0) { return 0; }

    int nw = NUM_THREADS;

    // Spin barrier
    std::atomic<int> barrier_count{0};
    std::atomic<int> barrier_epoch{0};
    auto barrier_wait = [&](int n) {
        int ep = barrier_epoch.load(std::memory_order_relaxed);
        int prev = barrier_count.fetch_add(1, std::memory_order_acq_rel);
        if (prev + 1 == n) {
            barrier_count.store(0, std::memory_order_relaxed);
            barrier_epoch.fetch_add(1, std::memory_order_release);
        } else {
            while (barrier_epoch.load(std::memory_order_acquire) == ep) {
                std::this_thread::yield();
            }
        }
    };

    std::vector<int> frontier, next_frontier;
    frontier.reserve(N); next_frontier.reserve(N);
    std::vector<int> order; order.reserve(N);

    visited[0].store(1, std::memory_order_relaxed);
    frontier.push_back(0);
    order.push_back(0);

    std::atomic<int> g_cursor{0};
    std::atomic<int> g_fs{0};
    const int* g_frontier_ptr = nullptr;
    std::atomic<bool> g_shutdown{false};

    std::vector<std::vector<int>> local_next(nw);
    for (auto& v : local_next) v.reserve(1 << 16);

    // Prefix sums for merging
    std::vector<int> local_sizes(nw, 0);

    auto process_level = [&](int tid) {
        local_next[tid].clear();
        int fs = g_fs.load(std::memory_order_relaxed);
        const int* fr = g_frontier_ptr;
        int i;
        while ((i = g_cursor.fetch_add(64, std::memory_order_relaxed)) < fs) {
            int end = std::min(i + 64, fs);
            for (int k = i; k < end; k++) {
                int u = fr[k];
                int jend = start[u+1];
                for (int j = start[u]; j < jend; j++) {
                    int nb = adj[j];
                    if (visited[nb].load(std::memory_order_relaxed)) continue;
                    uint8_t exp = 0;
                    if (visited[nb].compare_exchange_strong(exp, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed))
                        local_next[tid].push_back(nb);
                }
            }
        }
        local_sizes[tid] = (int)local_next[tid].size();
    };

    auto worker_fn = [&](int tid) {
        while (true) {
            // Wait for work signal (epoch change signals new work or shutdown)
            barrier_wait(nw);
            if (g_shutdown.load(std::memory_order_relaxed)) return;
            process_level(tid);
            barrier_wait(nw);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(nw - 1);
    for (int i = 1; i < nw; i++) threads.emplace_back(worker_fn, i);

    while (!frontier.empty()) {
        int fs = (int)frontier.size();
        if (fs < PARALLEL_THRESHOLD) {
            next_frontier.clear();
            for (int i = 0; i < fs; i++) {
                int u = frontier[i];
                int jend = start[u+1];
                for (int j = start[u]; j < jend; j++) {
                    int nb = adj[j];
                    if (visited[nb].load(std::memory_order_relaxed)) continue;
                    uint8_t exp = 0;
                    if (visited[nb].compare_exchange_strong(exp, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed)) {
                        next_frontier.push_back(nb);
                        order.push_back(nb);
                    }
                }
            }
            std::swap(frontier, next_frontier);
        } else {
            g_fs.store(fs, std::memory_order_relaxed);
            g_frontier_ptr = frontier.data();
            g_cursor.store(0, std::memory_order_relaxed);

            // Signal workers + do work ourselves (tid=0)
            barrier_wait(nw); // release workers
            process_level(0);
            barrier_wait(nw); // wait for workers done

            // Merge results
            // Compute prefix sums
            int total = 0;
            std::vector<int> offsets(nw+1, 0);
            for (int t = 0; t < nw; t++) offsets[t+1] = offsets[t] + local_sizes[t];
            total = offsets[nw];

            int base = (int)order.size();
            order.resize(base + total);
            next_frontier.resize(total);
            for (int t = 0; t < nw; t++) {
                int off = offsets[t];
                int sz = local_sizes[t];
                if (sz > 0) {
                    memcpy(&next_frontier[off], local_next[t].data(), sz * sizeof(int));
                    memcpy(&order[base + off], local_next[t].data(), sz * sizeof(int));
                }
            }
            std::swap(frontier, next_frontier);
        }
    }

    g_shutdown.store(true, std::memory_order_relaxed);
    barrier_wait(nw); // release workers to see shutdown
    for (auto& t : threads) t.join();

    // OUTPUT
    for (int v : order) std::cout << v << "\n";
    return 0;
}
