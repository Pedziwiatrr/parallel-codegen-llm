#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <algorithm>

static const int NUM_THREADS = 16;

struct Pool2 {
    int nt;
    std::vector<std::thread> workers;
    std::function<void(int)> task;
    std::atomic<bool> stop_{false};
    std::atomic<int> wgen{0};
    std::atomic<int> done{0};
    std::mutex m;
    std::condition_variable cv_w, cv_d;

    void init(int n) {
        nt = n;
        for (int i = 0; i < n; i++) {
            workers.emplace_back([this, i](){
                int seen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(m);
                    cv_w.wait(lk, [&]{ return wgen.load() != seen || stop_.load(); });
                    seen = wgen.load();
                    lk.unlock();
                    if (stop_.load()) return;
                    task(i);
                    if (done.fetch_add(1) + 1 == nt) {
                        std::unique_lock<std::mutex> lk2(m);
                        cv_d.notify_one();
                    }
                }
            });
        }
    }
    void run(std::function<void(int)> f) {
        task = std::move(f);
        done.store(0);
        {
            std::unique_lock<std::mutex> lk(m);
            wgen.fetch_add(1);
            cv_w.notify_all();
        }
        std::unique_lock<std::mutex> lk(m);
        cv_d.wait(lk, [&]{ return done.load() == nt; });
    }
    void stop() {
        stop_.store(true);
        {
            std::unique_lock<std::mutex> lk(m);
            wgen.fetch_add(1);
            cv_w.notify_all();
        }
        for (auto& w : workers) w.join();
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int N, M;
    std::cin >> N >> M;

    std::vector<int> deg(N, 0);
    std::vector<std::pair<int,int>> edges(M);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        edges[i] = {u, v};
        deg[u]++;
        deg[v]++;
    }
    std::vector<int> ptr(N+1, 0);
    for (int i = 0; i < N; i++) ptr[i+1] = ptr[i] + deg[i];
    std::vector<int> adj_list(2*M);
    {
        std::vector<int> pos(N, 0);
        for (auto& [u, v] : edges) {
            adj_list[ptr[u] + pos[u]++] = v;
            adj_list[ptr[v] + pos[v]++] = u;
        }
    }
    edges.clear();

    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> frontier(N);
    std::vector<int> next_frontier(N);
    std::vector<int> order;
    order.reserve(N);

    visited[0].store(1, std::memory_order_relaxed);
    frontier[0] = 0;
    int frontier_size = 1;
    order.push_back(0);

    Pool2 pool;
    pool.init(NUM_THREADS);

    std::vector<std::vector<int>> lnext(NUM_THREADS), lorder(NUM_THREADS);

    while (frontier_size > 0) {
        int fs = frontier_size;
        bool use_parallel = (fs >= 256);

        if (!use_parallel) {
            int ns = 0;
            for (int idx = 0; idx < fs; idx++) {
                int curr = frontier[idx];
                for (int e = ptr[curr]; e < ptr[curr+1]; e++) {
                    int nb = adj_list[e];
                    uint8_t exp2 = 0;
                    if (visited[nb].compare_exchange_strong(exp2, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed)) {
                        next_frontier[ns++] = nb;
                        order.push_back(nb);
                    }
                }
            }
            frontier_size = ns;
            std::swap(frontier, next_frontier);
        } else {
            for (int i = 0; i < NUM_THREADS; i++) {
                lnext[i].clear();
                lorder[i].clear();
            }

            pool.run([&](int tid) {
                auto& ln = lnext[tid];
                auto& lo = lorder[tid];
                int chunk = (fs + NUM_THREADS - 1) / NUM_THREADS;
                int start = tid * chunk;
                int end = std::min(start + chunk, fs);
                for (int idx = start; idx < end; idx++) {
                    int curr = frontier[idx];
                    for (int e = ptr[curr]; e < ptr[curr+1]; e++) {
                        int nb = adj_list[e];
                        uint8_t exp2 = 0;
                        if (visited[nb].compare_exchange_strong(exp2, 1,
                                std::memory_order_relaxed, std::memory_order_relaxed)) {
                            ln.push_back(nb);
                            lo.push_back(nb);
                        }
                    }
                }
            });

            int ns = 0;
            for (int i = 0; i < NUM_THREADS; i++) {
                for (int v : lnext[i]) next_frontier[ns++] = v;
                for (int v : lorder[i]) order.push_back(v);
            }
            frontier_size = ns;
            std::swap(frontier, next_frontier);
        }
    }

    pool.stop();

    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
