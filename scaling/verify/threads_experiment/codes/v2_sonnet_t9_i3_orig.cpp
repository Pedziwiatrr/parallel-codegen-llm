#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <algorithm>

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

    const int NUM_THREADS = 16;
    const int PARALLEL_THRESHOLD = 1024;

    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(false, std::memory_order_relaxed);

    std::vector<int> order;
    order.reserve(N);

    std::vector<int> frontier;
    frontier.reserve(N);
    frontier.push_back(0);
    visited[0].store(true, std::memory_order_relaxed);

    std::vector<std::vector<int>> local_next(NUM_THREADS);

    // Thread pool using generation-based signaling
    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    int work_gen = 0;       // incremented to signal new work
    int done_count = 0;     // how many workers finished current round
    int active_workers = 0; // how many workers are expected this round
    bool shutdown = false;
    std::function<void(int)> task_fn;

    std::vector<std::thread> pool(NUM_THREADS - 1);
    for (int t = 0; t < NUM_THREADS - 1; t++) {
        pool[t] = std::thread([&, t]() {
            int tid = t + 1;
            int my_gen = 0;
            while (true) {
                std::unique_lock<std::mutex> lock(mtx);
                cv_work.wait(lock, [&]{ return shutdown || work_gen != my_gen; });
                if (shutdown) return;
                my_gen = work_gen;
                auto fn = task_fn;
                lock.unlock();

                fn(tid);

                lock.lock();
                done_count++;
                if (done_count == active_workers) {
                    cv_done.notify_one();
                }
            }
        });
    }

    auto run_parallel = [&](std::function<void(int)> fn, int ntasks) {
        {
            std::unique_lock<std::mutex> lock(mtx);
            task_fn = fn;
            active_workers = ntasks - 1; // workers handle ntasks-1, main handles 1
            done_count = 0;
            work_gen++;
        }
        cv_work.notify_all();
        fn(0); // main thread does tid=0
        std::unique_lock<std::mutex> lock(mtx);
        cv_done.wait(lock, [&]{ return done_count == active_workers; });
    };

    while (!frontier.empty()) {
        for (int v : frontier) order.push_back(v);
        int fsize = (int)frontier.size();
        for (int t = 0; t < NUM_THREADS; t++) local_next[t].clear();

        if (fsize < PARALLEL_THRESHOLD) {
            for (int i = 0; i < fsize; i++) {
                int curr = frontier[i];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        local_next[0].push_back(nb);
                    }
                }
            }
        } else {
            int chunk = (fsize + NUM_THREADS - 1) / NUM_THREADS;
            run_parallel([&](int t) {
                int start = t * chunk;
                int end = std::min(start + chunk, fsize);
                auto& lnext = local_next[t];
                for (int i = start; i < end; i++) {
                    int curr = frontier[i];
                    for (int nb : adj[curr]) {
                        bool expected = false;
                        if (visited[nb].compare_exchange_strong(expected, true,
                                std::memory_order_acq_rel, std::memory_order_relaxed)) {
                            lnext.push_back(nb);
                        }
                    }
                }
            }, NUM_THREADS);
        }

        frontier.clear();
        for (int t = 0; t < NUM_THREADS; t++)
            frontier.insert(frontier.end(), local_next[t].begin(), local_next[t].end());
    }

    {
        std::unique_lock<std::mutex> lock(mtx);
        shutdown = true;
    }
    cv_work.notify_all();
    for (auto& th : pool) th.join();

    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
