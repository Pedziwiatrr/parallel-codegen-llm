#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <algorithm>

static const int NT = 16;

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
    std::vector<int> xadj(N+1, 0);
    for (int i = 0; i < N; i++) xadj[i+1] = xadj[i] + deg[i];
    std::vector<int> adjlist(2*M);
    { std::vector<int> pos(N,0); for (auto& [u,v]:edges){adjlist[xadj[u]+pos[u]++]=v;adjlist[xadj[v]+pos[v]++]=u;} }
    edges.clear();

    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> cur_frontier(N), nxt_frontier(N);
    std::vector<std::vector<int>> local_nxt(NT);
    for (int t = 0; t < NT; t++) local_nxt[t].reserve(1<<17);

    std::vector<int> order;
    order.reserve(N);

    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    std::atomic<int> work_idx{0};
    int workers_done = 0;
    int work_epoch = 0;   // incremented each time new work is issued
    int stop_epoch = -1;  // set to signal stop
    int cur_fs = 1;

    visited[0].store(1, std::memory_order_relaxed);
    cur_frontier[0] = 0;

    auto worker = [&](int tid) {
        int seen_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]{ return work_epoch != seen_epoch || stop_epoch >= 0; });
                if (stop_epoch >= 0) return;
                seen_epoch = work_epoch;
            }
            local_nxt[tid].clear();
            const int CHUNK = 128;
            int fs = cur_fs;
            while (true) {
                int beg = work_idx.fetch_add(CHUNK, std::memory_order_relaxed);
                if (beg >= fs) break;
                int end = std::min(beg + CHUNK, fs);
                for (int i = beg; i < end; i++) {
                    int u = cur_frontier[i];
                    for (int j = xadj[u]; j < xadj[u+1]; j++) {
                        int nb = adjlist[j];
                        uint8_t exp = 0;
                        if (visited[nb].compare_exchange_strong(exp, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed))
                            local_nxt[tid].push_back(nb);
                    }
                }
            }
            {
                std::unique_lock<std::mutex> lk(mtx);
                workers_done++;
                if (workers_done == NT - 1) cv_done.notify_one();
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 1; t < NT; t++) pool.emplace_back(worker, t);

    const int PAR_THRESHOLD = 4096;

    while (cur_fs > 0) {
        int fs = cur_fs;

        if (fs < PAR_THRESHOLD) {
            int nxt = 0;
            for (int i = 0; i < fs; i++) {
                int u = cur_frontier[i];
                order.push_back(u);
                for (int j = xadj[u]; j < xadj[u+1]; j++) {
                    int nb = adjlist[j];
                    if (visited[nb].load(std::memory_order_relaxed) == 0) {
                        uint8_t exp = 0;
                        if (visited[nb].compare_exchange_strong(exp, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed))
                            nxt_frontier[nxt++] = nb;
                    }
                }
            }
            cur_fs = nxt;
            std::swap(cur_frontier, nxt_frontier);
        } else {
            for (int i = 0; i < fs; i++) order.push_back(cur_frontier[i]);

            work_idx.store(0, std::memory_order_relaxed);
            {
                std::unique_lock<std::mutex> lk(mtx);
                workers_done = 0;
                work_epoch++;
                cv_work.notify_all();
            }

            // Master also works
            local_nxt[0].clear();
            const int CHUNK = 128;
            while (true) {
                int beg = work_idx.fetch_add(CHUNK, std::memory_order_relaxed);
                if (beg >= fs) break;
                int end = std::min(beg + CHUNK, fs);
                for (int i = beg; i < end; i++) {
                    int u = cur_frontier[i];
                    for (int j = xadj[u]; j < xadj[u+1]; j++) {
                        int nb = adjlist[j];
                        uint8_t exp = 0;
                        if (visited[nb].compare_exchange_strong(exp, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed))
                            local_nxt[0].push_back(nb);
                    }
                }
            }

            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_done.wait(lk, [&]{ return workers_done == NT - 1; });
            }

            int off = 0;
            for (int t = 0; t < NT; t++) {
                int sz = (int)local_nxt[t].size();
                if (sz) {
                    std::copy(local_nxt[t].begin(), local_nxt[t].end(), nxt_frontier.data()+off);
                    off += sz;
                }
            }
            cur_fs = off;
            std::swap(cur_frontier, nxt_frontier);
        }
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        stop_epoch = 0;
        cv_work.notify_all();
    }
    for (auto& th : pool) th.join();

    // OUTPUT
    for (int v : order) std::cout << v << "\n";
    return 0;
}
