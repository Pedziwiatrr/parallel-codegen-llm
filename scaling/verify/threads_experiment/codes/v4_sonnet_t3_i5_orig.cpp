#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <mutex>

static const int NUM_THREADS = 16;
static const int PAR_THRESHOLD = 512;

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
    std::vector<int> xadj(N + 1, 0);
    for (int i = 0; i < N; i++) xadj[i+1] = xadj[i] + deg[i];
    std::vector<int> adj_list(xadj[N]);
    std::vector<int> pos(N, 0);
    for (auto& [u, v] : edges) {
        adj_list[xadj[u] + pos[u]++] = v;
        adj_list[xadj[v] + pos[v]++] = u;
    }
    edges.clear(); pos.clear(); deg.clear();

    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> frontier_a(N), frontier_b(N);
    int* cur_frontier = frontier_a.data();
    int* next_frontier = frontier_b.data();

    visited[0].store(1, std::memory_order_relaxed);
    cur_frontier[0] = 0;
    int cur_size = 1;

    std::vector<int> order;
    order.reserve(N);
    order.push_back(0);

    // Thread pool
    std::atomic<int> go_signal{0};
    std::atomic<int> done_count{0};
    std::atomic<bool> shutdown_flag{false};
    std::atomic<int> next_write{0};

    struct alignas(64) ThreadBuf {
        std::vector<int> local;
    };
    std::vector<ThreadBuf> tbufs(NUM_THREADS);

    std::atomic<int> task_cur_size{0};
    // Use atomic pointers to avoid volatile issues
    std::atomic<int*> task_cur{nullptr};
    std::atomic<int*> task_next{nullptr};
    std::atomic<int> task_nthreads{0};

    auto do_work = [&](int tid, int nthreads, int cs, int* cf, int* nf) {
        int block = (cs + nthreads - 1) / nthreads;
        int beg = tid * block;
        int end = std::min(beg + block, cs);

        auto& local = tbufs[tid].local;
        local.clear();

        for (int idx = beg; idx < end; idx++) {
            int u = cf[idx];
            for (int j = xadj[u]; j < xadj[u+1]; j++) {
                int v = adj_list[j];
                if (visited[v].load(std::memory_order_relaxed) == 0) {
                    uint8_t exp = 0;
                    if (visited[v].compare_exchange_strong(exp, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed)) {
                        local.push_back(v);
                    }
                }
            }
        }

        int lsz = (int)local.size();
        if (lsz > 0) {
            int off = next_write.fetch_add(lsz, std::memory_order_relaxed);
            for (int k = 0; k < lsz; k++) nf[off + k] = local[k];
        }
    };

    auto worker_func = [&](int tid) {
        int last_go = 0;
        while (true) {
            int g;
            int spin = 0;
            while ((g = go_signal.load(std::memory_order_acquire)) == last_go) {
                if (shutdown_flag.load(std::memory_order_relaxed)) return;
                if (++spin > 1000) std::this_thread::yield();
            }
            last_go = g;
            if (shutdown_flag.load(std::memory_order_relaxed)) return;

            int nthreads = task_nthreads.load(std::memory_order_relaxed);
            int cs = task_cur_size.load(std::memory_order_relaxed);
            int* cf = task_cur.load(std::memory_order_relaxed);
            int* nf = task_next.load(std::memory_order_relaxed);

            if (tid < nthreads) {
                do_work(tid, nthreads, cs, cf, nf);
            }

            done_count.fetch_add(1, std::memory_order_release);
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(NUM_THREADS - 1);
    for (int i = 1; i < NUM_THREADS; i++) {
        workers.emplace_back(worker_func, i);
    }

    auto dispatch_and_wait = [&](int nthreads, int cs, int* cf, int* nf) {
        task_nthreads.store(nthreads, std::memory_order_relaxed);
        task_cur_size.store(cs, std::memory_order_relaxed);
        task_cur.store(cf, std::memory_order_relaxed);
        task_next.store(nf, std::memory_order_relaxed);
        next_write.store(0, std::memory_order_relaxed);
        done_count.store(0, std::memory_order_relaxed);

        // Release to workers
        go_signal.fetch_add(1, std::memory_order_release);

        // Thread 0 does its share
        do_work(0, nthreads, cs, cf, nf);

        // Wait for all NUM_THREADS-1 worker threads to finish
        int spin = 0;
        while (done_count.load(std::memory_order_acquire) < NUM_THREADS - 1) {
            if (++spin > 1000) std::this_thread::yield();
        }
        // At this point all workers have done done_count.fetch_add with release,
        // and we read with acquire, so all their writes to nf are visible.
    };

    while (cur_size > 0) {
        if (cur_size < PAR_THRESHOLD) {
            int ns = 0;
            for (int i = 0; i < cur_size; i++) {
                int u = cur_frontier[i];
                for (int j = xadj[u]; j < xadj[u+1]; j++) {
                    int v = adj_list[j];
                    if (visited[v].load(std::memory_order_relaxed) == 0) {
                        uint8_t exp = 0;
                        if (visited[v].compare_exchange_strong(exp, 1,
                                std::memory_order_relaxed, std::memory_order_relaxed)) {
                            next_frontier[ns++] = v;
                        }
                    }
                }
            }
            for (int i = 0; i < ns; i++) order.push_back(next_frontier[i]);
            std::swap(cur_frontier, next_frontier);
            cur_size = ns;
        } else {
            dispatch_and_wait(NUM_THREADS, cur_size, cur_frontier, next_frontier);

            int ns = next_write.load(std::memory_order_relaxed);
            for (int i = 0; i < ns; i++) order.push_back(next_frontier[i]);
            std::swap(cur_frontier, next_frontier);
            cur_size = ns;
        }
    }

    shutdown_flag.store(true, std::memory_order_relaxed);
    go_signal.fetch_add(1, std::memory_order_release);
    for (auto& t : workers) t.join();

    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
