#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <functional>
#include <cstring>
#include <algorithm>
#include <numeric>

static const int NUM_THREADS = 16;

struct Barrier {
    int n;
    std::atomic<int> count{0};
    std::atomic<int> gen{0};
    void wait() {
        int g = gen.load(std::memory_order_relaxed);
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            count.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            int spin = 0;
            while (gen.load(std::memory_order_acquire) == g) {
                if (++spin > 500) { std::this_thread::yield(); spin = 0; }
            }
        }
    }
};

static Barrier bar;
static std::atomic<int> phase_ctr{0};
static std::atomic<bool> g_shutdown{false};
static std::function<void(int)> g_work;

static void worker(int tid) {
    int my_phase = 0;
    while (true) {
        int spin = 0;
        while (phase_ctr.load(std::memory_order_acquire) == my_phase) {
            if (++spin > 1000) { std::this_thread::yield(); spin = 0; }
        }
        my_phase = phase_ctr.load(std::memory_order_relaxed);
        if (g_shutdown.load(std::memory_order_relaxed)) break;
        g_work(tid);
        bar.wait();
    }
}

static void run_all(std::function<void(int)> fn) {
    g_work = fn;
    phase_ctr.fetch_add(1, std::memory_order_release);
    fn(0);
    bar.wait();
}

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

    std::vector<int> start(N + 1, 0);
    for (int i = 0; i < N; i++) start[i+1] = start[i] + deg[i];
    std::vector<int> adj(2 * M);
    {
        std::vector<int> pos(N, 0);
        for (auto& [u, v] : edges) {
            adj[start[u] + pos[u]++] = v;
            adj[start[v] + pos[v]++] = u;
        }
    }
    edges.clear(); deg.clear();

    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    bar.n = NUM_THREADS;
    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS - 1);
    for (int i = 1; i < NUM_THREADS; i++)
        threads.emplace_back(worker, i);

    std::vector<int> frontier(N), next_frontier(N);
    frontier[0] = 0;
    int frontier_size = 1;
    visited[0].store(1, std::memory_order_relaxed);

    std::vector<std::vector<int>> local_bufs(NUM_THREADS);
    for (int t = 0; t < NUM_THREADS; t++) local_bufs[t].reserve(1 << 17);
    std::vector<int> sizes(NUM_THREADS, 0);
    std::vector<int> offsets(NUM_THREADS + 1, 0);

    std::vector<int> order;
    order.reserve(N);
    order.push_back(0);

    const int PAR_THRESHOLD = 4096;

    while (frontier_size > 0) {
        if (frontier_size < PAR_THRESHOLD) {
            int ns = 0;
            for (int i = 0; i < frontier_size; i++) {
                int u = frontier[i];
                for (int j = start[u]; j < start[u+1]; j++) {
                    int v = adj[j];
                    uint8_t exp = 0;
                    if (visited[v].compare_exchange_strong(exp, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed)) {
                        next_frontier[ns++] = v;
                    }
                }
            }
            for (int i = 0; i < ns; i++) order.push_back(next_frontier[i]);
            std::memcpy(frontier.data(), next_frontier.data(), ns * sizeof(int));
            frontier_size = ns;
        } else {
            int fs = frontier_size;
            for (int t = 0; t < NUM_THREADS; t++) local_bufs[t].clear();

            // Phase 1: parallel process frontier into local buffers
            auto phase1 = [&](int tid) {
                int chunk = (fs + NUM_THREADS - 1) / NUM_THREADS;
                int lo = tid * chunk;
                int hi = std::min(lo + chunk, fs);
                auto& lb = local_bufs[tid];
                for (int i = lo; i < hi; i++) {
                    int u = frontier[i];
                    for (int j = start[u]; j < start[u+1]; j++) {
                        int v = adj[j];
                        uint8_t exp = 0;
                        if (visited[v].compare_exchange_strong(exp, 1,
                                std::memory_order_relaxed, std::memory_order_relaxed)) {
                            lb.push_back(v);
                        }
                    }
                }
                sizes[tid] = (int)lb.size();
            };
            run_all(phase1);

            // Sequential prefix sum
            offsets[0] = 0;
            for (int t = 0; t < NUM_THREADS; t++)
                offsets[t+1] = offsets[t] + sizes[t];
            int ns = offsets[NUM_THREADS];

            // Phase 2: parallel scatter into next_frontier and order
            // We'll just do it sequentially for scatter since it's simple
            // and order needs to be filled too
            // Actually do parallel scatter
            auto phase2 = [&](int tid) {
                int off = offsets[tid];
                auto& lb = local_bufs[tid];
                int sz = (int)lb.size();
                std::memcpy(next_frontier.data() + off, lb.data(), sz * sizeof(int));
            };
            run_all(phase2);

            for (int i = 0; i < ns; i++) order.push_back(next_frontier[i]);
            std::memcpy(frontier.data(), next_frontier.data(), ns * sizeof(int));
            frontier_size = ns;
        }
    }

    g_shutdown.store(true, std::memory_order_relaxed);
    phase_ctr.fetch_add(1, std::memory_order_release);
    for (auto& t : threads) t.join();

    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
