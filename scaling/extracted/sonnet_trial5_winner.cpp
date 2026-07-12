#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <functional>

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

    const int NUM_THREADS = std::max(1, (int)std::thread::hardware_concurrency());
    const int PARALLEL_THRESHOLD = NUM_THREADS * 16;

    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(false, std::memory_order_relaxed);
    visited[0].store(true, std::memory_order_relaxed);

    std::vector<int> current_frontier;
    current_frontier.reserve(N);
    current_frontier.push_back(0);

    std::vector<int> all_visited_vertices;
    all_visited_vertices.reserve(N);
    all_visited_vertices.push_back(0);

    std::vector<std::vector<int>> local_next(NUM_THREADS);
    for (auto& v : local_next) v.reserve(1024);

    std::vector<int> next_frontier;
    next_frontier.reserve(N);

    // Thread pool state
    std::mutex pool_mutex;
    std::condition_variable cv_work, cv_done;
    std::atomic<int> task_idx(0);
    std::atomic<int> threads_done(0);
    int frontier_size_shared = 0;
    int actual_threads_shared = 0;
    bool pool_shutdown = false;
    bool work_ready = false;
    int work_generation = 0;

    std::vector<std::thread> pool;
    pool.reserve(NUM_THREADS);

    for (int t = 0; t < NUM_THREADS; t++) {
        pool.emplace_back([&, t]() {
            int last_gen = 0;
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(pool_mutex);
                    cv_work.wait(lk, [&]{ return pool_shutdown || work_generation != last_gen; });
                    if (pool_shutdown) return;
                    last_gen = work_generation;
                }
                if (t >= actual_threads_shared) {
                    int done = threads_done.fetch_add(1, std::memory_order_acq_rel) + 1;
                    if (done == NUM_THREADS) {
                        std::unique_lock<std::mutex> lk(pool_mutex);
                        cv_done.notify_all();
                    }
                    continue;
                }
                std::vector<int>& local = local_next[t];
                int fs = frontier_size_shared;
                int chunk = std::max(1, (fs + actual_threads_shared * 4 - 1) / (actual_threads_shared * 4));
                while (true) {
                    int start = task_idx.fetch_add(chunk, std::memory_order_relaxed);
                    if (start >= fs) break;
                    int end = std::min(start + chunk, fs);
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
                }
                int done = threads_done.fetch_add(1, std::memory_order_acq_rel) + 1;
                if (done == NUM_THREADS) {
                    std::unique_lock<std::mutex> lk(pool_mutex);
                    cv_done.notify_all();
                }
            }
        });
    }

    while (!current_frontier.empty()) {
        int frontier_size = (int)current_frontier.size();
        next_frontier.clear();

        if (frontier_size < PARALLEL_THRESHOLD) {
            for (int i = 0; i < frontier_size; i++) {
                int curr = current_frontier[i];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        next_frontier.push_back(nb);
                        all_visited_vertices.push_back(nb);
                    }
                }
            }
        } else {
            int actual_threads = std::min(NUM_THREADS, frontier_size);
            for (int t = 0; t < actual_threads; t++) local_next[t].clear();

            task_idx.store(0, std::memory_order_relaxed);
            threads_done.store(0, std::memory_order_relaxed);
            frontier_size_shared = frontier_size;
            actual_threads_shared = actual_threads;

            {
                std::unique_lock<std::mutex> lk(pool_mutex);
                work_generation++;
                work_ready = true;
                cv_work.notify_all();
            }

            {
                std::unique_lock<std::mutex> lk(pool_mutex);
                cv_done.wait(lk, [&]{ return threads_done.load(std::memory_order_acquire) == NUM_THREADS; });
            }

            for (int t = 0; t < actual_threads; t++) {
                for (int v : local_next[t]) {
                    next_frontier.push_back(v);
                    all_visited_vertices.push_back(v);
                }
            }
        }

        current_frontier.swap(next_frontier);
    }

    {
        std::unique_lock<std::mutex> lk(pool_mutex);
        pool_shutdown = true;
        work_generation++;
        cv_work.notify_all();
    }
    for (auto& th : pool) th.join();

    for (int v : all_visited_vertices) {
        std::cout << v << "\n";
    }

    return 0;
}
