#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <algorithm>

static const int NUM_THREADS = 16;
static const int CHUNK_SIZE = 512;
static const int PARALLEL_THRESHOLD = 2000;

struct Barrier {
    std::mutex mtx;
    std::condition_variable cv;
    int count, total, generation;
    Barrier(int n) : count(n), total(n), generation(0) {}
    void wait() {
        std::unique_lock<std::mutex> lk(mtx);
        int gen = generation;
        if (--count == 0) { count = total; generation++; cv.notify_all(); }
        else cv.wait(lk, [&]{ return generation != gen; });
    }
};

static std::vector<std::vector<int>>* g_adj;
static std::atomic<uint8_t>* g_visited;
static int* g_buffers[2];
static std::atomic<int> g_frontier_idx;
static std::atomic<int> g_frontier_size;
static std::atomic<int> g_next_frontier_tail;
static std::atomic<int> g_task_index;
static std::atomic<bool> g_done_flag;

void worker_func(int tid, Barrier* barrier) {
    while (true) {
        int fidx = g_frontier_idx.load(std::memory_order_acquire);
        int* frontier = g_buffers[fidx];
        int* next_frontier = g_buffers[fidx ^ 1];
        int frontier_size = g_frontier_size.load(std::memory_order_acquire);

        while (true) {
            int start = g_task_index.fetch_add(CHUNK_SIZE, std::memory_order_relaxed);
            if (start >= frontier_size) break;
            int end = std::min(start + CHUNK_SIZE, frontier_size);
            for (int i = start; i < end; i++) {
                int curr = frontier[i];
                for (int nb : (*g_adj)[curr]) {
                    uint8_t zero = 0;
                    if (g_visited[nb].compare_exchange_strong(zero, 1,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        int pos = g_next_frontier_tail.fetch_add(1, std::memory_order_relaxed);
                        next_frontier[pos] = nb;
                    }
                }
            }
        }

        barrier->wait();
        barrier->wait();

        if (g_done_flag.load(std::memory_order_acquire)) break;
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
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);
    visited[0].store(1, std::memory_order_relaxed);

    std::vector<int> seq_frontier, seq_next;
    seq_frontier.reserve(N);
    seq_next.reserve(N);
    seq_frontier.push_back(0);

    while (!seq_frontier.empty() && (int)seq_frontier.size() < PARALLEL_THRESHOLD) {
        seq_next.clear();
        for (int curr : seq_frontier) {
            for (int nb : adj[curr]) {
                uint8_t zero = 0;
                if (visited[nb].compare_exchange_strong(zero, 1,
                        std::memory_order_relaxed, std::memory_order_relaxed)) {
                    seq_next.push_back(nb);
                }
            }
        }
        seq_frontier.swap(seq_next);
    }

    if (!seq_frontier.empty()) {
        std::vector<int> buf0(N), buf1(N);

        g_adj = &adj;
        g_visited = visited.data();
        g_buffers[0] = buf0.data();
        g_buffers[1] = buf1.data();
        g_frontier_idx.store(0, std::memory_order_relaxed);
        g_done_flag.store(false, std::memory_order_relaxed);

        int fsz = (int)seq_frontier.size();
        for (int i = 0; i < fsz; i++) buf0[i] = seq_frontier[i];
        g_frontier_size.store(fsz, std::memory_order_relaxed);
        g_next_frontier_tail.store(0, std::memory_order_relaxed);
        g_task_index.store(0, std::memory_order_relaxed);

        Barrier barrier(NUM_THREADS);

        std::vector<std::thread> threads;
        threads.reserve(NUM_THREADS - 1);
        for (int t = 1; t < NUM_THREADS; t++) {
            threads.emplace_back(worker_func, t, &barrier);
        }

        while (true) {
            int fidx = g_frontier_idx.load(std::memory_order_acquire);
            int* frontier = g_buffers[fidx];
            int* next_frontier = g_buffers[fidx ^ 1];
            int frontier_size = g_frontier_size.load(std::memory_order_acquire);

            while (true) {
                int start = g_task_index.fetch_add(CHUNK_SIZE, std::memory_order_relaxed);
                if (start >= frontier_size) break;
                int end = std::min(start + CHUNK_SIZE, frontier_size);
                for (int i = start; i < end; i++) {
                    int curr = frontier[i];
                    for (int nb : (*g_adj)[curr]) {
                        uint8_t zero = 0;
                        if (g_visited[nb].compare_exchange_strong(zero, 1,
                                std::memory_order_acq_rel, std::memory_order_relaxed)) {
                            int pos = g_next_frontier_tail.fetch_add(1, std::memory_order_relaxed);
                            next_frontier[pos] = nb;
                        }
                    }
                }
            }

            barrier.wait();

            int nf = g_next_frontier_tail.load(std::memory_order_relaxed);
            if (nf == 0) {
                g_done_flag.store(true, std::memory_order_release);
            } else {
                g_frontier_idx.store(fidx ^ 1, std::memory_order_release);
                g_frontier_size.store(nf, std::memory_order_release);
                g_next_frontier_tail.store(0, std::memory_order_release);
                g_task_index.store(0, std::memory_order_release);
            }

            barrier.wait();

            if (g_done_flag.load(std::memory_order_acquire)) break;
        }

        for (auto& t : threads) t.join();
    }

    // OUTPUT
    for (int i = 0; i < N; i++) {
        if (visited[i].load(std::memory_order_relaxed)) {
            std::cout << i << "\n";
        }
    }
    return 0;
}
