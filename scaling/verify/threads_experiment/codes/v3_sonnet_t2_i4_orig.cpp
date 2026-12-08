#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <condition_variable>

static const int MAX_THREADS = 16;
static const int PARALLEL_THRESHOLD = 1024;

static int num_threads;

static std::vector<std::vector<int>>* g_adj;
static std::atomic<uint8_t>* g_visited;
static int* g_next_buf;
static std::atomic<int> g_next_size;
static int* g_frontier_data;
static int g_frontier_size;

static std::vector<int> g_local_bufs[MAX_THREADS];

static std::mutex g_mutex;
static std::condition_variable g_cv_workers;
static std::condition_variable g_cv_main;
static int g_phase = 0;
static int g_workers_done = 0;
static bool g_terminate = false;
static bool g_work_ready = false;

void worker_func(int tid) {
    std::vector<int>& local_buf = g_local_bufs[tid];
    int last_phase = 0;

    while (true) {
        {
            std::unique_lock<std::mutex> lock(g_mutex);
            g_cv_workers.wait(lock, [&]{ return g_work_ready && (g_phase != last_phase || g_terminate); });
            if (g_terminate) return;
            last_phase = g_phase;
        }

        int fsize = g_frontier_size;
        int* frontier_data = g_frontier_data;
        int chunk = (fsize + num_threads - 1) / num_threads;
        int start = tid * chunk;
        int end = std::min(start + chunk, fsize);

        local_buf.clear();
        for (int i = start; i < end; i++) {
            int u = frontier_data[i];
            for (int nb : (*g_adj)[u]) {
                uint8_t expected = 0;
                if (g_visited[nb].compare_exchange_strong(expected, 1,
                        std::memory_order_relaxed, std::memory_order_relaxed)) {
                    local_buf.push_back(nb);
                }
            }
        }

        int local_count = (int)local_buf.size();
        if (local_count > 0) {
            int base = g_next_size.fetch_add(local_count, std::memory_order_relaxed);
            std::memcpy(g_next_buf + base, local_buf.data(), local_count * sizeof(int));
        }

        {
            std::unique_lock<std::mutex> lock(g_mutex);
            g_workers_done++;
            if (g_workers_done == num_threads) {
                g_work_ready = false;
                g_cv_main.notify_one();
            }
        }
    }
}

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
    for (int i = 0; i < N; i++)
        visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> next_buf(N);

    g_adj = &adj;
    g_visited = visited.data();
    g_next_buf = next_buf.data();

    for (int t = 0; t < MAX_THREADS; t++)
        g_local_bufs[t].reserve(1 << 18);

    num_threads = MAX_THREADS;
    std::thread workers[MAX_THREADS];
    for (int t = 0; t < num_threads; t++)
        workers[t] = std::thread(worker_func, t);

    std::vector<int> order;
    order.reserve(N);

    visited[0].store(1, std::memory_order_relaxed);
    order.push_back(0);

    std::vector<int> frontier_a, frontier_b;
    frontier_a.reserve(N);
    frontier_b.reserve(N);
    frontier_a.push_back(0);

    std::vector<int>* cur = &frontier_a;
    std::vector<int>* nxt = &frontier_b;

    while (!cur->empty()) {
        int fsize = (int)cur->size();
        nxt->clear();

        if (fsize < PARALLEL_THRESHOLD) {
            for (int i = 0; i < fsize; i++) {
                int u = (*cur)[i];
                for (int nb : adj[u]) {
                    uint8_t expected = 0;
                    if (visited[nb].compare_exchange_strong(expected, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed)) {
                        nxt->push_back(nb);
                    }
                }
            }
        } else {
            g_frontier_data = cur->data();
            g_frontier_size = fsize;
            g_next_size.store(0, std::memory_order_relaxed);

            {
                std::unique_lock<std::mutex> lock(g_mutex);
                g_workers_done = 0;
                g_phase++;
                g_work_ready = true;
                g_cv_workers.notify_all();
            }

            {
                std::unique_lock<std::mutex> lock(g_mutex);
                g_cv_main.wait(lock, []{ return !g_work_ready; });
            }

            int nsize = g_next_size.load(std::memory_order_relaxed);
            nxt->resize(nsize);
            if (nsize > 0)
                std::memcpy(nxt->data(), next_buf.data(), nsize * sizeof(int));
        }

        for (int v : *nxt)
            order.push_back(v);

        std::swap(cur, nxt);
    }

    {
        std::unique_lock<std::mutex> lock(g_mutex);
        g_terminate = true;
        g_work_ready = true;
        g_phase++;
        g_cv_workers.notify_all();
    }

    for (int t = 0; t < num_threads; t++)
        workers[t].join();

    // OUTPUT
    for (int v : order)
        std::cout << v << "\n";

    return 0;
}
