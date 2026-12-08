#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>

static const int NUM_THREADS = 16;
static const int PARALLEL_THRESHOLD = 1024;

int main() {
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

    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(false, std::memory_order_relaxed);

    std::vector<int> order;
    order.reserve(N);

    std::vector<int> frontier, next_frontier;
    frontier.reserve(N);
    next_frontier.reserve(N);
    frontier.push_back(0);
    visited[0].store(true, std::memory_order_relaxed);

    std::vector<std::vector<int>> local_next(NUM_THREADS);
    for (auto& v : local_next) v.reserve(1 << 14);

    // Thread pool
    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    int epoch = 0;
    int tasks_done = 0;
    bool stop_pool = false;
    std::function<void(int)> task_func;

    std::vector<std::thread> pool;
    pool.reserve(NUM_THREADS - 1);
    for (int t = 1; t < NUM_THREADS; t++) {
        pool.emplace_back([&, t]() {
            int my_epoch = 0;
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_work.wait(lk, [&]{ return epoch != my_epoch || stop_pool; });
                    if (stop_pool) return;
                    my_epoch = epoch;
                }
                task_func(t);
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    tasks_done++;
                    if (tasks_done == NUM_THREADS - 1)
                        cv_done.notify_one();
                }
            }
        });
    }

    auto run_parallel = [&]() {
        {
            std::unique_lock<std::mutex> lk(mtx);
            tasks_done = 0;
            epoch++;
            cv_work.notify_all();
        }
        task_func(0);
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]{ return tasks_done == NUM_THREADS - 1; });
        }
    };

    while (!frontier.empty()) {
        for (int v : frontier) order.push_back(v);
        int fsize = (int)frontier.size();

        if (fsize < PARALLEL_THRESHOLD) {
            next_frontier.clear();
            for (int i = 0; i < fsize; i++) {
                int curr = frontier[i];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        next_frontier.push_back(nb);
                    }
                }
            }
            frontier.swap(next_frontier);
        } else {
            for (int t = 0; t < NUM_THREADS; t++) local_next[t].clear();
            task_func = [&](int t) {
                int start = (long long)t * fsize / NUM_THREADS;
                int end   = (long long)(t + 1) * fsize / NUM_THREADS;
                auto& my_next = local_next[t];
                for (int i = start; i < end; i++) {
                    int curr = frontier[i];
                    for (int nb : adj[curr]) {
                        bool expected = false;
                        if (visited[nb].compare_exchange_strong(expected, true,
                                std::memory_order_acq_rel, std::memory_order_relaxed)) {
                            my_next.push_back(nb);
                        }
                    }
                }
            };
            run_parallel();
            frontier.clear();
            for (int t = 0; t < NUM_THREADS; t++)
                frontier.insert(frontier.end(), local_next[t].begin(), local_next[t].end());
        }
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        stop_pool = true;
        cv_work.notify_all();
    }
    for (auto& th : pool) th.join();

    // OUTPUT
    for (int v : order) std::cout << v << "\n";
    return 0;
}
