#include <iostream>
#include <vector>
#include <thread>
#include <atomic>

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

    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(false, std::memory_order_relaxed);

    std::vector<int> current_frontier;
    std::vector<int> next_frontier;

    visited[0].store(true, std::memory_order_relaxed);
    current_frontier.push_back(0);

    unsigned int max_threads = std::thread::hardware_concurrency();
    if (max_threads == 0) max_threads = 4;

    std::vector<int> visited_vertices;
    visited_vertices.push_back(0);

    const int PARALLEL_THRESHOLD = 1000;

    while (!current_frontier.empty()) {
        next_frontier.clear();
        int frontier_size = (int)current_frontier.size();

        if (frontier_size < PARALLEL_THRESHOLD) {
            // Sequential processing for small frontiers
            for (int i = 0; i < frontier_size; i++) {
                int curr = current_frontier[i];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                        next_frontier.push_back(nb);
                        visited_vertices.push_back(nb);
                    }
                }
            }
        } else {
            unsigned int num_threads = std::min((unsigned int)frontier_size, max_threads);
            std::vector<std::vector<int>> local_next(num_threads);
            std::vector<std::thread> threads;
            threads.reserve(num_threads);

            int chunk = (frontier_size + (int)num_threads - 1) / (int)num_threads;

            for (unsigned int t = 0; t < num_threads; t++) {
                int start = t * chunk;
                int end = std::min(start + chunk, frontier_size);
                threads.emplace_back([&adj, &visited, &local_next, &current_frontier, t, start, end]() {
                    std::vector<int>& my_next = local_next[t];
                    for (int i = start; i < end; i++) {
                        int curr = current_frontier[i];
                        for (int nb : adj[curr]) {
                            bool expected = false;
                            if (visited[nb].compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                                my_next.push_back(nb);
                            }
                        }
                    }
                });
            }

            for (auto& th : threads) th.join();

            for (unsigned int t = 0; t < num_threads; t++) {
                for (int v : local_next[t]) {
                    next_frontier.push_back(v);
                    visited_vertices.push_back(v);
                }
            }
        }

        current_frontier.swap(next_frontier);
    }

    for (int v : visited_vertices) {
        std::cout << v << "\n";
    }

    return 0;
}
