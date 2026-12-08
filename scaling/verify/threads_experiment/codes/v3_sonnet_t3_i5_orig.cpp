#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <cstring>

static const int MAX_THREADS = 16;
static int num_threads;

static const std::vector<std::vector<int>>* g_adj;
static std::atomic<int>* g_visited;
static int* g_frontier;
static int  g_frontier_size;
static int* g_next_frontier;
static std::atomic<int> g_next_size;

static std::vector<int> local_buf[MAX_THREADS];

static std::mutex g_mutex;
static std::condition_variable g_cv_go;
static std::condition_variable g_cv_done;
static int g_go_phase{0};
static int g_done_count{0};
static bool g_shutdown{false};

static void worker(int tid) {
    int my_go = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lk(g_mutex);
            g_cv_go.wait(lk, [&]{ return g_go_phase != my_go || g_shutdown; });
            if (g_shutdown) return;
            my_go = g_go_phase;
        }

        int fsize = g_frontier_size;
        int chunk = (fsize + num_threads - 1) / num_threads;
        int start = tid * chunk;
        int end = std::min(start + chunk, fsize);

        local_buf[tid].clear();
        const auto& adj = *g_adj;
        for (int i = start; i < end; i++) {
            int u = g_frontier[i];
            for (int nb : adj[u]) {
                int exp = 0;
                if (g_visited[nb].compare_exchange_strong(exp, 1,
                        std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    local_buf[tid].push_back(nb);
                }
            }
        }

        int sz = (int)local_buf[tid].size();
        if (sz > 0) {
            int slot = g_next_size.fetch_add(sz, std::memory_order_relaxed);
            memcpy(g_next_frontier + slot, local_buf[tid].data(), sz * sizeof(int));
        }

        {
            std::lock_guard<std::mutex> lk(g_mutex);
            g_done_count++;
        }
        g_cv_done.notify_one();
    }
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int N, M;
    std::cin >> N >> M;
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < M; i++) {
        int u, v; std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    num_threads = (int)std::thread::hardware_concurrency();
    if (num_threads < 1) num_threads = 1;
    if (num_threads > MAX_THREADS) num_threads = MAX_THREADS;

    std::vector<std::atomic<int>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> fa(N), fb(N);
    std::vector<int> result;
    result.reserve(N);

    g_adj = &adj;
    g_visited = visited.data();
    g_frontier = fa.data();
    g_next_frontier = fb.data();

    std::thread workers[MAX_THREADS];
    for (int t = 0; t < num_threads; t++)
        workers[t] = std::thread(worker, t);

    visited[0].store(1, std::memory_order_relaxed);
    fa[0] = 0;
    g_frontier_size = 1;
    result.push_back(0);

    const int PAR_THRESHOLD = 512;

    while (g_frontier_size > 0) {
        g_next_size.store(0, std::memory_order_relaxed);

        if (g_frontier_size < PAR_THRESHOLD) {
            const auto& adj2 = *g_adj;
            local_buf[0].clear();
            for (int i = 0; i < g_frontier_size; i++) {
                int u = g_frontier[i];
                for (int nb : adj2[u]) {
                    int exp = 0;
                    if (visited[nb].compare_exchange_strong(exp, 1,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        local_buf[0].push_back(nb);
                    }
                }
            }
            int sz = (int)local_buf[0].size();
            if (sz) memcpy(g_next_frontier, local_buf[0].data(), sz * sizeof(int));
            g_next_size.store(sz, std::memory_order_relaxed);
        } else {
            {
                std::lock_guard<std::mutex> lk(g_mutex);
                g_done_count = 0;
                g_go_phase++;
            }
            g_cv_go.notify_all();
            {
                std::unique_lock<std::mutex> lk(g_mutex);
                g_cv_done.wait(lk, []{ return g_done_count == num_threads; });
            }
        }

        int ns = g_next_size.load(std::memory_order_relaxed);
        for (int i = 0; i < ns; i++) result.push_back(g_next_frontier[i]);

        std::swap(g_frontier, g_next_frontier);
        g_frontier_size = ns;
    }

    {
        std::lock_guard<std::mutex> lk(g_mutex);
        g_shutdown = true;
        g_go_phase++;
    }
    g_cv_go.notify_all();
    for (int t = 0; t < num_threads; t++) workers[t].join();

    // OUTPUT
    for (int v : result) std::cout << v << "\n";
    return 0;
}
