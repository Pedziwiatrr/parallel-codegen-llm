#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <mutex>
#include <condition_variable>

static const int NUM_THREADS = 16;

struct Barrier {
    int count;
    int total;
    int generation;
    std::mutex mtx;
    std::condition_variable cv;

    Barrier(int n) : count(n), total(n), generation(0) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mtx);
        int gen = generation;
        if (--count == 0) {
            generation++;
            count = total;
            cv.notify_all();
        } else {
            cv.wait(lock, [this, gen] { return generation != gen; });
        }
    }
};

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

    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> order;
    order.reserve(N);

    std::vector<int> frontier;
    frontier.reserve(N);
    frontier.push_back(0);
    visited[0].store(1, std::memory_order_relaxed);

    std::vector<std::vector<int>> local_next(NUM_THREADS);
    for (auto& lv : local_next) lv.reserve(4096);

    std::atomic<int> fsize(0);

    Barrier bar1(NUM_THREADS + 1);
    Barrier bar2(NUM_THREADS + 1);

    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS);

    auto worker2 = [&](int tid) {
        while (true) {
            bar1.arrive_and_wait();
            int fs = fsize.load(std::memory_order_acquire);
            if (fs < 0) return;

            local_next[tid].clear();
            int chunk = (fs + NUM_THREADS - 1) / NUM_THREADS;
            int start = tid * chunk;
            int end = std::min(start + chunk, fs);

            for (int i = start; i < end; i++) {
                int curr = frontier[i];
                for (int nb : adj[curr]) {
                    uint8_t expected = 0;
                    if (visited[nb].compare_exchange_strong(expected, 1,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        local_next[tid].push_back(nb);
                    }
                }
            }
            bar2.arrive_and_wait();
        }
    };

    for (int t = 0; t < NUM_THREADS; t++)
        threads.emplace_back(worker2, t);

    while (!frontier.empty()) {
        for (int v : frontier) order.push_back(v);
        int fs = (int)frontier.size();

        if (fs < 4096) {
            std::vector<int> next;
            for (int i = 0; i < fs; i++) {
                int curr = frontier[i];
                for (int nb : adj[curr]) {
                    uint8_t expected = 0;
                    if (visited[nb].compare_exchange_strong(expected, 1,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        next.push_back(nb);
                    }
                }
            }
            frontier = std::move(next);
        } else {
            fsize.store(fs, std::memory_order_release);
            bar1.arrive_and_wait();
            bar2.arrive_and_wait();
            frontier.clear();
            for (int t = 0; t < NUM_THREADS; t++)
                for (int v : local_next[t])
                    frontier.push_back(v);
        }
    }

    fsize.store(-1, std::memory_order_release);
    bar1.arrive_and_wait();
    for (auto& th : threads) th.join();

    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
