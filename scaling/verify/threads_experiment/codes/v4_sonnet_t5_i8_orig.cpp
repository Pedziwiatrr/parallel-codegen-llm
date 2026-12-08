#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <cstring>

static const int NTHREADS = 15;
static const int CHUNK = 512;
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
        edges[i] = {u, v}; deg[u]++; deg[v]++;
    }
    std::vector<int> off(N + 1, 0);
    for (int i = 0; i < N; i++) off[i+1] = off[i] + deg[i];
    std::vector<int> adj(2 * M);
    {
        std::vector<int> pos(off.begin(), off.end());
        for (auto& [u, v] : edges) { adj[pos[u]++] = v; adj[pos[v]++] = u; }
    }
    edges.clear();

    std::vector<std::atomic<int>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> buf0(N), buf1(N);
    std::atomic<int> next_size{0};
    std::atomic<int> work_idx{0};
    std::vector<int> order;
    order.reserve(N);

    int cur_fs = 0;
    int* cur_fp = nullptr;
    int* nxt_fp = nullptr;

    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    int global_phase = 0;
    int workers_done = 0;
    bool shutdown = false;

    auto do_chunk = [&](int* cfp, int fs, int* nfp) {
        std::vector<int> lb;
        lb.reserve(512);
        while (true) {
            int start = work_idx.fetch_add(CHUNK, std::memory_order_relaxed);
            if (start >= fs) break;
            int end = std::min(start + CHUNK, fs);
            for (int i = start; i < end; i++) {
                int u = cfp[i];
                for (int j = off[u]; j < off[u+1]; j++) {
                    int nb = adj[j];
                    int ex = 0;
                    if (visited[nb].compare_exchange_strong(ex, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed))
                        lb.push_back(nb);
                }
            }
        }
        if (!lb.empty()) {
            int pos = next_size.fetch_add((int)lb.size(), std::memory_order_relaxed);
            for (int x : lb) nfp[pos++] = x;
        }
    };

    int worker_phase_seen = 0;

    auto worker = [&](int) {
        int my_phase = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]{ return global_phase != my_phase || shutdown; });
                if (shutdown) return;
                my_phase = global_phase;
            }
            do_chunk(cur_fp, cur_fs, nxt_fp);
            {
                std::unique_lock<std::mutex> lk(mtx);
                workers_done++;
                cv_done.notify_one();
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(NTHREADS);
    for (int i = 0; i < NTHREADS; i++) threads.emplace_back(worker, i);

    visited[0].store(1, std::memory_order_relaxed);
    buf0[0] = 0;
    int frontier_size = 1;
    int* cur_buf = buf0.data();
    int* nxt_buf = buf1.data();

    while (frontier_size > 0) {
        for (int i = 0; i < frontier_size; i++) order.push_back(cur_buf[i]);

        if (frontier_size >= PAR_THRESHOLD) {
            next_size.store(0, std::memory_order_relaxed);
            work_idx.store(0, std::memory_order_relaxed);
            cur_fp = cur_buf;
            nxt_fp = nxt_buf;
            cur_fs = frontier_size;
            {
                std::unique_lock<std::mutex> lk(mtx);
                workers_done = 0;
                global_phase++;
                cv_work.notify_all();
            }
            do_chunk(cur_buf, frontier_size, nxt_buf);
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_done.wait(lk, [&]{ return workers_done == NTHREADS; });
            }
            frontier_size = next_size.load(std::memory_order_relaxed);
        } else {
            int ns = 0;
            for (int i = 0; i < frontier_size; i++) {
                int u = cur_buf[i];
                for (int j = off[u]; j < off[u+1]; j++) {
                    int nb = adj[j];
                    int ex = 0;
                    if (visited[nb].compare_exchange_strong(ex, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed))
                        nxt_buf[ns++] = nb;
                }
            }
            frontier_size = ns;
        }
        std::swap(cur_buf, nxt_buf);
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        shutdown = true;
        global_phase++;
        cv_work.notify_all();
    }
    for (auto& t : threads) t.join();

    // OUTPUT
    for (int v : order) std::cout << v << "\n";
    return 0;
}
