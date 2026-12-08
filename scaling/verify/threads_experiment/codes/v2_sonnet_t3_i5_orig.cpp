#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>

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
    const int SEQ_THRESHOLD = NUM_THREADS * 32;

    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> order;
    order.reserve(N);
    std::vector<int> frontier;
    frontier.reserve(N);
    std::vector<std::vector<int>> local_next(NUM_THREADS);
    for (auto& lv : local_next) lv.reserve(4096);

    std::mutex mtx;
    std::condition_variable cv_workers, cv_main;
    int dispatch_gen = 0;
    int done_count = 0;
    bool shutdown = false;
    std::function<void(int)> task;

    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS);
    for (int t = 0; t < NUM_THREADS; t++) {
        threads.emplace_back([&, t]() {
            int my_gen = 0;
            while (true) {
                std::unique_lock<std::mutex> lk(mtx);
                cv_workers.wait(lk, [&]{ return dispatch_gen != my_gen || shutdown; });
                if (shutdown) return;
                my_gen = dispatch_gen;
                lk.unlock();
                task(t);
                lk.lock();
                done_count++;
                if (done_count == NUM_THREADS) cv_main.notify_one();
            }
        });
    }

    auto run_parallel = [&]() {
        std::unique_lock<std::mutex> lk(mtx);
        done_count = 0;
        dispatch_gen++;
        cv_workers.notify_all();
        cv_main.wait(lk, [&]{ return done_count == NUM_THREADS; });
    };

    if (N > 0) {
        visited[0].store(1, std::memory_order_relaxed);
        frontier.push_back(0);
        while (!frontier.empty()) {
            for (int v : frontier) order.push_back(v);
            int fsize = (int)frontier.size();
            for (auto& lv : local_next) lv.clear();
            if (fsize < SEQ_THRESHOLD) {
                for (int i = 0; i < fsize; i++) {
                    int curr = frontier[i];
                    for (int nb : adj[curr]) {
                        uint8_t exp = 0;
                        if (visited[nb].compare_exchange_strong(exp, 1,
                                std::memory_order_acq_rel, std::memory_order_relaxed))
                            local_next[0].push_back(nb);
                    }
                }
            } else {
                task = [&](int tid) {
                    int fs = (int)frontier.size();
                    int start = (int64_t)tid * fs / NUM_THREADS;
                    int end = (int64_t)(tid+1) * fs / NUM_THREADS;
                    auto& my = local_next[tid];
                    for (int i = start; i < end; i++) {
                        int curr = frontier[i];
                        for (int nb : adj[curr]) {
                            uint8_t exp = 0;
                            if (visited[nb].compare_exchange_strong(exp, 1,
                                    std::memory_order_acq_rel, std::memory_order_relaxed))
                                my.push_back(nb);
                        }
                    }
                };
                run_parallel();
            }
            frontier.clear();
            for (int t2 = 0; t2 < NUM_THREADS; t2++)
                for (int v : local_next[t2])
                    frontier.push_back(v);
        }
    }

    { std::unique_lock<std::mutex> lk(mtx); shutdown = true; cv_workers.notify_all(); }
    for (auto& t : threads) t.join();

    // OUTPUT
    for (int v : order) std::cout << v << "\n";
    return 0;
}
