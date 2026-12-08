#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <condition_variable>

static const int MAX_THREADS = 16;
static const int PARALLEL_THRESHOLD = 4096;
static const int LOCAL_BUF_SIZE = 1 << 16;

static std::atomic<int> frontier_idx;
static const int* current_frontier;
static int current_frontier_size;
static std::atomic<int> next_frontier_size;
static int* next_frontier;
static std::atomic<uint8_t>* visited_arr;
static const std::vector<std::vector<int>>* adj_ptr;
static int* local_buffers[MAX_THREADS];

struct Barrier {
    int total;
    std::atomic<int> count;
    std::atomic<int> generation;
    void init(int n) { total = n; count.store(0); generation.store(0); }
    void wait() {
        int gen = generation.load(std::memory_order_acquire);
        int c = count.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (c == total) {
            count.store(0, std::memory_order_release);
            generation.fetch_add(1, std::memory_order_release);
        } else {
            while (generation.load(std::memory_order_acquire) == gen)
                std::this_thread::yield();
        }
    }
};

static Barrier barrier_start;
static Barrier barrier_end;
static std::atomic<bool> done_flag;
static int num_threads;

static void worker(int tid) {
    while (true) {
        barrier_start.wait();
        if (done_flag.load(std::memory_order_acquire)) break;

        int* local_buf = local_buffers[tid];
        int local_count = 0;
        int sz = current_frontier_size;
        int chunk = std::max(1, std::min(512, sz / (num_threads * 4)));

        while (true) {
            int start = frontier_idx.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= sz) break;
            int end = std::min(start + chunk, sz);
            for (int i = start; i < end; i++) {
                int u = current_frontier[i];
                for (int nb : (*adj_ptr)[u]) {
                    uint8_t expected = 0;
                    if (visited_arr[nb].compare_exchange_strong(expected, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed)) {
                        local_buf[local_count++] = nb;
                        if (local_count == LOCAL_BUF_SIZE) {
                            int base = next_frontier_size.fetch_add(local_count, std::memory_order_relaxed);
                            memcpy(next_frontier + base, local_buf, local_count * sizeof(int));
                            local_count = 0;
                        }
                    }
                }
            }
        }

        if (local_count > 0) {
            int base = next_frontier_size.fetch_add(local_count, std::memory_order_relaxed);
            memcpy(next_frontier + base, local_buf, local_count * sizeof(int));
        }

        barrier_end.wait();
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

    // Decide thread count based on graph density
    double avg_degree = (N > 0) ? (2.0 * M / N) : 0.0;
    if (avg_degree < 3.0) {
        num_threads = 2;
    } else {
        num_threads = MAX_THREADS;
    }

    visited_arr = new std::atomic<uint8_t>[N];
    for (int i = 0; i < N; i++) visited_arr[i].store(0, std::memory_order_relaxed);
    adj_ptr = &adj;

    std::vector<int> frontier_a(N), frontier_b(N);
    int* frontiers[2] = { frontier_a.data(), frontier_b.data() };

    visited_arr[0].store(1, std::memory_order_relaxed);
    frontiers[0][0] = 0;
    int cur_size = 1;
    int cur = 0;

    std::vector<int> order;
    order.reserve(N);
    order.push_back(0);

    for (int i = 0; i < num_threads; i++)
        local_buffers[i] = new int[LOCAL_BUF_SIZE];

    barrier_start.init(num_threads + 1);
    barrier_end.init(num_threads + 1);
    done_flag.store(false, std::memory_order_relaxed);

    std::thread workers[MAX_THREADS];
    for (int i = 0; i < num_threads; i++)
        workers[i] = std::thread(worker, i);

    while (cur_size > 0) {
        int nxt = 1 - cur;
        int nxt_size = 0;

        if (cur_size >= PARALLEL_THRESHOLD) {
            current_frontier = frontiers[cur];
            current_frontier_size = cur_size;
            next_frontier = frontiers[nxt];
            next_frontier_size.store(0, std::memory_order_relaxed);
            frontier_idx.store(0, std::memory_order_relaxed);

            barrier_start.wait();
            barrier_end.wait();

            nxt_size = next_frontier_size.load(std::memory_order_relaxed);
        } else {
            int* cf = frontiers[cur];
            int* nf = frontiers[nxt];
            for (int i = 0; i < cur_size; i++) {
                int u = cf[i];
                for (int nb : adj[u]) {
                    uint8_t expected = 0;
                    if (visited_arr[nb].compare_exchange_strong(expected, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed)) {
                        nf[nxt_size++] = nb;
                    }
                }
            }
        }

        for (int i = 0; i < nxt_size; i++) order.push_back(frontiers[nxt][i]);
        cur_size = nxt_size;
        cur = nxt;
    }

    done_flag.store(true, std::memory_order_release);
    barrier_start.wait();

    for (int i = 0; i < num_threads; i++) workers[i].join();
    for (int i = 0; i < num_threads; i++) delete[] local_buffers[i];
    delete[] visited_arr;

    // OUTPUT
    for (int v : order) std::cout << v << "\n";
    return 0;
}
