#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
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

    const int NUM_THREADS = std::thread::hardware_concurrency() > 0
                            ? (int)std::thread::hardware_concurrency() : 4;

    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(false, std::memory_order_relaxed);

    std::vector<int> frontier;
    std::vector<int> next_frontier;
    std::vector<int> all_visited;

    visited[0].store(true, std::memory_order_relaxed);
    frontier.push_back(0);
    all_visited.push_back(0);

    std::vector<std::vector<int>> local_nexts(NUM_THREADS);

    while (!frontier.empty()) {
        int frontier_size = (int)frontier.size();
        next_frontier.clear();

        if (frontier_size < NUM_THREADS * 4) {
            // Sequential for small frontiers
            for (int i = 0; i < frontier_size; i++) {
                int curr = frontier[i];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        next_frontier.push_back(nb);
                        all_visited.push_back(nb);
                    }
                }
            }
        } else {
            for (int t = 0; t < NUM_THREADS; t++) {
                local_nexts[t].clear();
            }

            int chunk = (frontier_size + NUM_THREADS - 1) / NUM_THREADS;
            std::vector<std::thread> threads;
            threads.reserve(NUM_THREADS);

            for (int t = 0; t < NUM_THREADS; t++) {
                int start = t * chunk;
                int end = std::min(start + chunk, frontier_size);
                if (start >= frontier_size) break;
                threads.emplace_back([&, t, start, end]() {
                    for (int i = start; i < end; i++) {
                        int curr = frontier[i];
                        for (int nb : adj[curr]) {
                            bool expected = false;
                            if (visited[nb].compare_exchange_strong(expected, true,
                                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                                local_nexts[t].push_back(nb);
                            }
                        }
                    }
                });
            }

            for (auto& th : threads) th.join();

            for (int t = 0; t < NUM_THREADS; t++) {
                for (int v : local_nexts[t]) {
                    next_frontier.push_back(v);
                    all_visited.push_back(v);
                }
            }
        }

        frontier.swap(next_frontier);
    }

    auto ph_t2 = std::chrono::steady_clock::now(); // BENCH
    for (int v : all_visited) std::cout << v << "\n";
    std::cout.flush(); // BENCH
    auto ph_t3 = std::chrono::steady_clock::now(); // BENCH
    std::fprintf(stderr, "PHASE_PARSE_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t1 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_TOTAL_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_BFS_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t2 - ph_t1).count()); // BENCH
    std::fprintf(stderr, "PHASE_PRINT_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t2).count()); // BENCH
    return 0;
}
