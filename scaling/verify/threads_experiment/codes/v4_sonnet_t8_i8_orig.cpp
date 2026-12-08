#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <cstdint>
#include <numeric>

static const int NTHREADS = 16;
static const int PAR_THRESHOLD = 4096;

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int N, M;
    std::cin >> N >> M;

    std::vector<int> deg(N, 0);
    std::vector<std::pair<int,int>> edges(M);
    for (int i = 0; i < M; i++) {
        int u, v; std::cin >> u >> v;
        edges[i] = {u, v};
        deg[u]++; deg[v]++;
    }
    std::vector<int> csr_start(N+1, 0);
    for (int i = 0; i < N; i++) csr_start[i+1] = csr_start[i] + deg[i];
    std::vector<int> csr_adj(2*M);
    std::vector<int> pos(N, 0);
    for (auto& [u, v] : edges) {
        csr_adj[csr_start[u] + pos[u]++] = v;
        csr_adj[csr_start[v] + pos[v]++] = u;
    }
    edges.clear(); pos.clear();

    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);
    visited[0].store(1, std::memory_order_relaxed);

    std::vector<int> frontier, next_frontier;
    frontier.reserve(1 << 20);
    next_frontier.reserve(1 << 20);
    frontier.push_back(0);

    std::vector<int> order;
    order.reserve(N);
    order.push_back(0);

    std::vector<std::vector<int>> local_next(NTHREADS);
    for (int i = 0; i < NTHREADS; i++) local_next[i].reserve(1 << 16);

    // Worker coordination
    std::mutex work_mtx;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    int work_epoch = 0;
    int done_count = 0;
    bool shutdown = false;
    int active_workers = 0;
    int g_fs = 0;
    int g_nthreads = 0;

    auto worker_body = [&](int tid) {
        int my_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(work_mtx);
                work_cv.wait(lk, [&]{ return work_epoch != my_epoch || shutdown; });
                if (shutdown) return;
                my_epoch = work_epoch;
            }

            int fs = g_fs;
            int nthreads = g_nthreads;
            local_next[tid].clear();
            if (tid < nthreads) {
                int chunk = (fs + nthreads - 1) / nthreads;
                int beg = tid * chunk;
                int end = std::min(beg + chunk, fs);
                const int* fp = frontier.data();
                auto& ln = local_next[tid];
                for (int i = beg; i < end; i++) {
                    int u = fp[i];
                    for (int j = csr_start[u]; j < csr_start[u+1]; j++) {
                        int v = csr_adj[j];
                        uint8_t exp = 0;
                        if (visited[v].compare_exchange_strong(exp, 1,
                                std::memory_order_relaxed, std::memory_order_relaxed))
                            ln.push_back(v);
                    }
                }
            }

            {
                std::unique_lock<std::mutex> lk(work_mtx);
                done_count++;
                if (done_count == active_workers) done_cv.notify_one();
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(NTHREADS - 1);
    for (int i = 1; i < NTHREADS; i++)
        threads.emplace_back(worker_body, i);

    while (!frontier.empty()) {
        int fs = (int)frontier.size();

        if (fs < PAR_THRESHOLD) {
            // Sequential
            next_frontier.clear();
            const int* fp = frontier.data();
            for (int i = 0; i < fs; i++) {
                int u = fp[i];
                for (int j = csr_start[u]; j < csr_start[u+1]; j++) {
                    int v = csr_adj[j];
                    uint8_t exp = 0;
                    if (visited[v].compare_exchange_strong(exp, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed)) {
                        next_frontier.push_back(v);
                        order.push_back(v);
                    }
                }
            }
            std::swap(frontier, next_frontier);
        } else {
            int nthreads = std::min(NTHREADS, std::max(1, fs / 256));
            int workers_needed = nthreads - 1; // tid 1..nthreads-1

            g_fs = fs;
            g_nthreads = nthreads;

            // Wake workers
            {
                std::unique_lock<std::mutex> lk(work_mtx);
                active_workers = workers_needed;
                done_count = 0;
                work_epoch++;
                work_cv.notify_all();
            }

            // Main does tid=0
            local_next[0].clear();
            {
                int chunk = (fs + nthreads - 1) / nthreads;
                int end = std::min(chunk, fs);
                const int* fp = frontier.data();
                auto& ln = local_next[0];
                for (int i = 0; i < end; i++) {
                    int u = fp[i];
                    for (int j = csr_start[u]; j < csr_start[u+1]; j++) {
                        int v = csr_adj[j];
                        uint8_t exp = 0;
                        if (visited[v].compare_exchange_strong(exp, 1,
                                std::memory_order_relaxed, std::memory_order_relaxed))
                            ln.push_back(v);
                    }
                }
            }

            // Wait for workers
            if (workers_needed > 0) {
                std::unique_lock<std::mutex> lk(work_mtx);
                done_cv.wait(lk, [&]{ return done_count == active_workers; });
            }

            next_frontier.clear();
            for (int t = 0; t < nthreads; t++) {
                for (int v : local_next[t]) {
                    next_frontier.push_back(v);
                    order.push_back(v);
                }
            }
            std::swap(frontier, next_frontier);
        }
    }

    {
        std::unique_lock<std::mutex> lk(work_mtx);
        shutdown = true;
        work_cv.notify_all();
    }
    for (auto& t : threads) t.join();

    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
