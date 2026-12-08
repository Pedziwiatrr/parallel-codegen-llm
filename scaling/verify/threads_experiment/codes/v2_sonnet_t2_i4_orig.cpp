#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <algorithm>

static const int NUM_THREADS = 16;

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
    std::vector<int> frontier;
    frontier.reserve(N);
    std::vector<std::vector<int>> local_next(NUM_THREADS);

    visited[0].store(true, std::memory_order_relaxed);
    frontier.push_back(0);

    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    int epoch = 0;
    int worker_epoch[NUM_THREADS] = {};
    int done_count = 0;
    bool shutdown = false;
    const int* frontier_ptr = nullptr;
    int frontier_size = 0;

    auto worker_func = [&](int tid) {
        int my_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]{ return epoch != my_epoch || shutdown; });
                if (shutdown) return;
                my_epoch = epoch;
            }

            local_next[tid].clear();
            int fsize = frontier_size;
            int chunk = (fsize + NUM_THREADS - 1) / NUM_THREADS;
            int start = tid * chunk;
            int end = std::min(start + chunk, fsize);
            for (int i = start; i < end; i++) {
                int curr = frontier_ptr[i];
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        local_next[tid].push_back(nb);
                    }
                }
            }

            {
                std::unique_lock<std::mutex> lk(mtx);
                done_count++;
                if (done_count == NUM_THREADS) cv_done.notify_one();
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS);
    for (int t = 0; t < NUM_THREADS; t++) threads.emplace_back(worker_func, t);

    while (!frontier.empty()) {
        for (int v : frontier) order.push_back(v);
        int fsize = (int)frontier.size();

        if (fsize < 1024) {
            local_next[0].clear();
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
            frontier.swap(local_next[0]);
        } else {
            frontier_ptr = frontier.data();
            frontier_size = fsize;
            {
                std::unique_lock<std::mutex> lk(mtx);
                done_count = 0;
                epoch++;
            }
            cv_work.notify_all();
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_done.wait(lk, [&]{ return done_count == NUM_THREADS; });
            }
            frontier.clear();
            for (int t = 0; t < NUM_THREADS; t++) {
                frontier.insert(frontier.end(), local_next[t].begin(), local_next[t].end());
            }
        }
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        shutdown = true;
        epoch++;
    }
    cv_work.notify_all();
    for (auto& t : threads) t.join();

    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
