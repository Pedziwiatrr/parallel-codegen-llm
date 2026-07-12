#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>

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
    visited[0].store(true, std::memory_order_relaxed);

    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 4;
    if (num_threads > 16) num_threads = 16;

    std::vector<std::vector<int>> local_frontiers(num_threads);
    std::vector<int> current_frontier = {0};
    std::vector<int> next_frontier;

    std::mutex mtx;
    std::condition_variable cv_workers, cv_main;
    std::atomic<int> task_index{0};
    int frontier_size_shared = 0;
    int phase = 0; // incremented each level to wake workers
    int workers_done = 0;
    bool stop = false;

    auto worker_fn = [&](int tid) {
        int my_phase = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_workers.wait(lk, [&]{ return phase != my_phase || stop; });
                if (stop) break;
                my_phase = phase;
            }
            int fsz = frontier_size_shared;
            local_frontiers[tid].clear();
            while (true) {
                int idx = task_index.fetch_add(1, std::memory_order_relaxed);
                if (idx >= fsz) break;
                int curr = current_frontier[idx];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        local_frontiers[tid].push_back(nb);
                    }
                }
            }
            {
                std::unique_lock<std::mutex> lk(mtx);
                workers_done++;
                if (workers_done == (int)(num_threads - 1)) {
                    cv_main.notify_one();
                }
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(num_threads - 1);
    for (unsigned int t = 1; t < num_threads; t++) {
        threads.emplace_back(worker_fn, t);
    }

    const int PARALLEL_THRESHOLD = 64;

    while (!current_frontier.empty()) {
        int fsz = (int)current_frontier.size();
        next_frontier.clear();

        if (fsz < PARALLEL_THRESHOLD || num_threads == 1) {
            local_frontiers[0].clear();
            for (int idx = 0; idx < fsz; idx++) {
                int curr = current_frontier[idx];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        local_frontiers[0].push_back(nb);
                    }
                }
            }
            for (int v : local_frontiers[0]) next_frontier.push_back(v);
        } else {
            frontier_size_shared = fsz;
            task_index.store(0, std::memory_order_seq_cst);
            local_frontiers[0].clear();

            {
                std::unique_lock<std::mutex> lk(mtx);
                workers_done = 0;
                phase++;
                cv_workers.notify_all();
            }

            while (true) {
                int idx = task_index.fetch_add(1, std::memory_order_relaxed);
                if (idx >= fsz) break;
                int curr = current_frontier[idx];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        local_frontiers[0].push_back(nb);
                    }
                }
            }

            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_main.wait(lk, [&]{ return workers_done == (int)(num_threads - 1); });
            }

            for (unsigned int t = 0; t < num_threads; t++)
                for (int v : local_frontiers[t]) next_frontier.push_back(v);
        }

        std::swap(current_frontier, next_frontier);
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        stop = true;
        cv_workers.notify_all();
    }
    for (auto& th : threads) th.join();

    for (int i = 0; i < N; i++)
        if (visited[i].load(std::memory_order_relaxed))
            std::cout << i << "\n";

    return 0;
}
