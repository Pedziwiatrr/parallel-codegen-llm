#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <numeric>
#include <chrono>  // BENCH
#include <cstdio>  // BENCH

int main() {
    auto ph_t0 = std::chrono::steady_clock::now(); // BENCH
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int N, M;
    std::cin >> N >> M;
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    auto ph_t1 = std::chrono::steady_clock::now(); // BENCH

    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(false, std::memory_order_relaxed);

    std::vector<int> current_frontier;
    std::vector<int> next_frontier;
    std::vector<int> all_visited;
    all_visited.reserve(N);

    visited[0].store(true, std::memory_order_relaxed);
    current_frontier.push_back(0);

    const int num_threads = std::thread::hardware_concurrency() > 0
                            ? (int)std::thread::hardware_concurrency() : 4;

    // Higher threshold: only parallelize when frontier is large enough
    // to amortize thread creation cost
    const int PARALLEL_THRESHOLD = 1024;

    while (!current_frontier.empty()) {
        int frontier_size = (int)current_frontier.size();

        for (int node : current_frontier) all_visited.push_back(node);

        if (frontier_size < PARALLEL_THRESHOLD) {
            // Sequential processing
            for (int i = 0; i < frontier_size; i++) {
                int curr = current_frontier[i];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        next_frontier.push_back(nb);
                    }
                }
            }
        } else {
            int actual_threads = std::min(num_threads, frontier_size);
            std::vector<std::vector<int>> thread_next(actual_threads);

            // Pre-size thread_next to avoid reallocations
            for (int t = 0; t < actual_threads; t++) {
                thread_next[t].reserve(frontier_size / actual_threads + 16);
            }

            auto worker = [&](int tid, int start, int end) {
                std::vector<int>& local = thread_next[tid];
                for (int i = start; i < end; i++) {
                    int curr = current_frontier[i];
                    for (int nb : adj[curr]) {
                        bool expected = false;
                        if (visited[nb].compare_exchange_strong(expected, true,
                                std::memory_order_acq_rel, std::memory_order_relaxed)) {
                            local.push_back(nb);
                        }
                    }
                }
            };

            std::vector<std::thread> threads;
            threads.reserve(actual_threads);
            int chunk = (frontier_size + actual_threads - 1) / actual_threads;
            for (int t = 0; t < actual_threads; t++) {
                int start = t * chunk;
                int end = std::min(start + chunk, frontier_size);
                if (start < frontier_size) {
                    threads.emplace_back(worker, t, start, end);
                }
            }
            for (auto& th : threads) th.join();

            // Compute total size and reserve
            size_t total = 0;
            for (int t = 0; t < actual_threads; t++) total += thread_next[t].size();
            next_frontier.reserve(total);

            for (int t = 0; t < actual_threads; t++) {
                next_frontier.insert(next_frontier.end(),
                                     thread_next[t].begin(),
                                     thread_next[t].end());
            }
        }

        current_frontier.clear();
        std::swap(current_frontier, next_frontier);
    }

    auto ph_t2 = std::chrono::steady_clock::now(); // BENCH
    for (int node : all_visited) {
        std::cout << node << "\n";
    }

    std::cout.flush(); // BENCH
    auto ph_t3 = std::chrono::steady_clock::now(); // BENCH
    std::fprintf(stderr, "PHASE_PARSE_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t1 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_TOTAL_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_BFS_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t2 - ph_t1).count()); // BENCH
    std::fprintf(stderr, "PHASE_PRINT_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t2).count()); // BENCH
    return 0;
}
