#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>

int main() {
    int N, M;
    std::cin >> N >> M;
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    const int NUM_THREADS = std::thread::hardware_concurrency() > 0
                            ? (int)std::thread::hardware_concurrency() : 4;
    const int PARALLEL_THRESHOLD = 1000;

    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(false, std::memory_order_relaxed);

    std::vector<int> current_frontier;
    std::vector<int> next_frontier;
    std::vector<int> all_visited;

    visited[0].store(true, std::memory_order_relaxed);
    current_frontier.push_back(0);
    all_visited.push_back(0);

    while (!current_frontier.empty()) {
        int frontier_size = (int)current_frontier.size();
        next_frontier.clear();

        if (frontier_size < PARALLEL_THRESHOLD) {
            // Sequential processing for small frontiers
            for (int i = 0; i < frontier_size; i++) {
                int curr = current_frontier[i];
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
            // Parallel processing for large frontiers
            std::vector<std::vector<int>> local_next(NUM_THREADS);
            std::vector<std::vector<int>> local_visited(NUM_THREADS);

            int chunk = (frontier_size + NUM_THREADS - 1) / NUM_THREADS;

            std::vector<std::thread> threads;
            threads.reserve(NUM_THREADS);

            for (int t = 0; t < NUM_THREADS; t++) {
                int start = t * chunk;
                int end = std::min(start + chunk, frontier_size);
                if (start >= frontier_size) break;

                threads.emplace_back([&, t, start, end]() {
                    for (int i = start; i < end; i++) {
                        int curr = current_frontier[i];
                        for (int nb : adj[curr]) {
                            bool expected = false;
                            if (visited[nb].compare_exchange_strong(expected, true,
                                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                                local_next[t].push_back(nb);
                                local_visited[t].push_back(nb);
                            }
                        }
                    }
                });
            }

            for (auto& th : threads) {
                th.join();
            }

            for (int t = 0; t < NUM_THREADS; t++) {
                for (int v : local_next[t]) {
                    next_frontier.push_back(v);
                }
                for (int v : local_visited[t]) {
                    all_visited.push_back(v);
                }
            }
        }

        current_frontier.swap(next_frontier);
    }

    for (int v : all_visited) {
        std::cout << v << "\n";
    }

    return 0;
}
