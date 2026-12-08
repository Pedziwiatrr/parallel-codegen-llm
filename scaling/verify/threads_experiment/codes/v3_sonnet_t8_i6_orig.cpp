#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <algorithm>

static const int MAX_THREADS = 16;
static const int PAR_THRESHOLD = 1000;

struct CVBarrier {
    std::mutex mtx;
    std::condition_variable cv;
    int count, n, generation;
    void init(int n_) { n = n_; count = n_; generation = 0; }
    void wait() {
        std::unique_lock<std::mutex> lk(mtx);
        int gen = generation;
        if (--count == 0) { count = n; generation++; cv.notify_all(); }
        else cv.wait(lk, [&]{ return generation != gen; });
    }
};

static int num_threads;
static std::thread workers[MAX_THREADS];
static CVBarrier barrier1, barrier2;
static std::vector<std::vector<int>>* adj_ptr;
static std::atomic<int>* visited_ptr;
static std::vector<int> frontier_a, frontier_b;
static std::vector<int>* cur_frontier;
static std::vector<int>* nxt_frontier;
static std::atomic<int> nxt_size;
static std::atomic<bool> done_flag;
static int cur_frontier_size_val;
static std::vector<int> local_buf[MAX_THREADS];

void worker_func(int tid) {
    while (true) {
        barrier2.wait();
        if (done_flag.load(std::memory_order_acquire)) {
            barrier1.wait();
            break;
        }
        int fsize = cur_frontier_size_val;
        int chunk = (fsize + num_threads - 1) / num_threads;
        int start = tid * chunk;
        int end = std::min(start + chunk, fsize);
        auto& adj = *adj_ptr;
        std::atomic<int>* visited = visited_ptr;
        auto& lbuf = local_buf[tid];
        lbuf.clear();
        for (int i = start; i < end; i++) {
            int u = (*cur_frontier)[i];
            for (int nb : adj[u]) {
                int expected = 0;
                if (visited[nb].compare_exchange_strong(expected, 1,
                        std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    lbuf.push_back(nb);
                }
            }
        }
        int my_count = (int)lbuf.size();
        int slot = nxt_size.fetch_add(my_count, std::memory_order_relaxed);
        auto& nxt = *nxt_frontier;
        for (int i = 0; i < my_count; i++) nxt[slot + i] = lbuf[i];
        barrier1.wait();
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
    std::vector<std::atomic<int>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);
    std::vector<int> result;
    result.reserve(N);
    visited[0].store(1, std::memory_order_relaxed);
    result.push_back(0);

    frontier_a.resize(N);
    frontier_b.resize(N);
    cur_frontier = &frontier_a;
    nxt_frontier = &frontier_b;
    adj_ptr = &adj;
    visited_ptr = visited.data();
    num_threads = MAX_THREADS;
    done_flag.store(false, std::memory_order_relaxed);
    barrier1.init(num_threads + 1);
    barrier2.init(num_threads + 1);
    for (int i = 0; i < num_threads; i++) local_buf[i].reserve(65536);
    for (int i = 0; i < num_threads; i++) workers[i] = std::thread(worker_func, i);

    (*cur_frontier)[0] = 0;
    int cur_size = 1;

    while (cur_size > 0) {
        if (cur_size < PAR_THRESHOLD) {
            int nxt_sz = 0;
            for (int i = 0; i < cur_size; i++) {
                int u = (*cur_frontier)[i];
                for (int nb : adj[u]) {
                    int expected = 0;
                    if (visited[nb].compare_exchange_strong(expected, 1,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        (*nxt_frontier)[nxt_sz++] = nb;
                        result.push_back(nb);
                    }
                }
            }
            std::swap(cur_frontier, nxt_frontier);
            cur_size = nxt_sz;
        } else {
            nxt_size.store(0, std::memory_order_relaxed);
            cur_frontier_size_val = cur_size;
            barrier2.wait();
            barrier1.wait();
            int nxt_sz = nxt_size.load(std::memory_order_acquire);
            for (int i = 0; i < nxt_sz; i++) result.push_back((*nxt_frontier)[i]);
            std::swap(cur_frontier, nxt_frontier);
            cur_size = nxt_sz;
        }
    }

    done_flag.store(true, std::memory_order_release);
    barrier2.wait();
    barrier1.wait();
    for (int i = 0; i < num_threads; i++) workers[i].join();

    // OUTPUT
    for (int v : result) std::cout << v << "\n";
    return 0;
}
