#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>

static const int NUM_THREADS = 16;
static const int PAR_THRESHOLD = 16384;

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

    std::vector<int> frontier, next_frontier;
    frontier.reserve(N);
    next_frontier.reserve(N);
    frontier.push_back(0);
    visited[0].store(1, std::memory_order_relaxed);

    std::vector<std::vector<int>> local_next(NUM_THREADS);
    for (int t = 0; t < NUM_THREADS; t++) local_next[t].reserve(1 << 16);

    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    std::atomic<int> work_epoch{0};
    std::atomic<int> done_count{0};
    std::atomic<int> done_epoch{0};
    std::atomic<bool> shutdown{false};
    const int* frontier_ptr = nullptr;
    int frontier_size = 0;

    auto worker = [&](int tid) {
        int last_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]{ return work_epoch.load(std::memory_order_acquire) != last_epoch || shutdown.load(std::memory_order_acquire); });
            }
            if (shutdown.load(std::memory_order_acquire)) return;
            last_epoch = work_epoch.load(std::memory_order_acquire);

            int fsize = frontier_size;
            int chunk = (fsize + NUM_THREADS - 1) / NUM_THREADS;
            int start = tid * chunk;
            int end = std::min(start + chunk, fsize);

            auto& local = local_next[tid];
            local.clear();

            for (int i = start; i < end; i++) {
                int curr = frontier_ptr[i];
                for (int nb : adj[curr]) {
                    uint8_t exp = 0;
                    if (visited[nb].load(std::memory_order_relaxed) == 0 &&
                        visited[nb].compare_exchange_strong(exp, 1, std::memory_order_relaxed, std::memory_order_relaxed)) {
                        local.push_back(nb);
                    }
                }
            }

            int cnt = done_count.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (cnt == NUM_THREADS) {
                std::unique_lock<std::mutex> lk(mtx);
                done_epoch.fetch_add(1, std::memory_order_release);
                cv_done.notify_one();
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS);
    for (int t = 0; t < NUM_THREADS; t++) threads.emplace_back(worker, t);

    while (!frontier.empty()) {
        for (int v : frontier) order.push_back(v);
        int fsize = (int)frontier.size();

        if (fsize >= PAR_THRESHOLD) {
            frontier_ptr = frontier.data();
            frontier_size = fsize;
            done_count.store(0, std::memory_order_release);
            int expected_done = done_epoch.load(std::memory_order_acquire) + 1;
            {
                std::unique_lock<std::mutex> lk(mtx);
                work_epoch.fetch_add(1, std::memory_order_release);
                cv_work.notify_all();
            }
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_done.wait(lk, [&]{ return done_epoch.load(std::memory_order_acquire) >= expected_done; });
            }
            next_frontier.clear();
            for (int t = 0; t < NUM_THREADS; t++)
                for (int v : local_next[t]) next_frontier.push_back(v);
        } else {
            next_frontier.clear();
            for (int i = 0; i < fsize; i++) {
                int curr = frontier[i];
                for (int nb : adj[curr]) {
                    if (visited[nb].load(std::memory_order_relaxed) == 0) {
                        uint8_t exp = 0;
                        if (visited[nb].compare_exchange_strong(exp, 1, std::memory_order_relaxed, std::memory_order_relaxed)) {
                            next_frontier.push_back(nb);
                        }
                    }
                }
            }
        }

        std::swap(frontier, next_frontier);
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        shutdown.store(true, std::memory_order_release);
        cv_work.notify_all();
    }
    for (auto& t : threads) t.join();

    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
