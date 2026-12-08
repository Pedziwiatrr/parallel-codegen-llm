#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <numeric>
#include <cstring>

static const int NUM_THREADS = 15;
static const int PAR_THRESHOLD = 4096;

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
    std::vector<int> starts(N+1, 0);
    for (int i = 0; i < N; i++) starts[i+1] = starts[i] + deg[i];
    std::vector<int> adj_list(starts[N]);
    std::vector<int> pos(N, 0);
    for (auto& [u, v] : edges) {
        adj_list[starts[u] + pos[u]++] = v;
        adj_list[starts[v] + pos[v]++] = u;
    }
    edges.clear(); pos.clear(); deg.clear();

    std::vector<std::atomic<int>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> frontier(N), next_frontier(N);
    std::atomic<int> next_size{0};
    visited[0].store(1, std::memory_order_relaxed);
    frontier[0] = 0;
    int curr_size = 1;

    std::vector<int> order;
    order.reserve(N);
    order.push_back(0);

    // Spin-based barrier for worker threads
    std::atomic<int> work_phase{0};      // incremented each level to wake workers
    std::atomic<int> done_count{0};      // workers increment when done
    std::atomic<bool> shutdown_flag{false};
    std::atomic<int> frontier_idx{0};
    int cs_shared = 0;

    std::vector<std::vector<int>> local_bufs(NUM_THREADS);
    for (auto& b : local_bufs) b.reserve(1 << 16);

    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    int mutex_phase = 0;
    int mutex_done = 0;

    std::vector<std::thread> threads;
    for (int ti = 0; ti < NUM_THREADS; ti++) {
        threads.emplace_back([&, ti]() {
            int my_phase = 0;
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_work.wait(lk, [&]{ return mutex_phase != my_phase || shutdown_flag.load(std::memory_order_relaxed); });
                    if (shutdown_flag.load(std::memory_order_relaxed)) return;
                    my_phase = mutex_phase;
                }

                int cs = cs_shared;
                auto& local = local_bufs[ti];
                local.clear();
                const int CHUNK = 128;
                while (true) {
                    int from = frontier_idx.fetch_add(CHUNK, std::memory_order_relaxed);
                    if (from >= cs) break;
                    int to = (from + CHUNK < cs) ? from + CHUNK : cs;
                    for (int fi = from; fi < to; fi++) {
                        int u = frontier[fi];
                        int es = starts[u], ee = starts[u+1];
                        for (int ei = es; ei < ee; ei++) {
                            int nb = adj_list[ei];
                            int expected = 0;
                            if (visited[nb].compare_exchange_strong(expected, 1,
                                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                                local.push_back(nb);
                            }
                        }
                    }
                }

                if (!local.empty()) {
                    int base = next_size.fetch_add((int)local.size(), std::memory_order_relaxed);
                    for (int j = 0; j < (int)local.size(); j++)
                        next_frontier[base + j] = local[j];
                }

                {
                    std::unique_lock<std::mutex> lk(mtx);
                    mutex_done++;
                    if (mutex_done == NUM_THREADS) cv_done.notify_one();
                }
            }
        });
    }

    while (curr_size > 0) {
        next_size.store(0, std::memory_order_relaxed);
        int cs = curr_size;

        // Estimate total edges in frontier
        long long edge_count = 0;
        int sample_limit = cs < 512 ? cs : 512;
        for (int i = 0; i < sample_limit; i++)
            edge_count += starts[frontier[i]+1] - starts[frontier[i]];
        if (sample_limit < cs)
            edge_count = edge_count * cs / sample_limit;

        if (cs < PAR_THRESHOLD && edge_count < PAR_THRESHOLD) {
            // Sequential BFS level
            for (int i = 0; i < cs; i++) {
                int u = frontier[i];
                for (int ei = starts[u]; ei < starts[u+1]; ei++) {
                    int nb = adj_list[ei];
                    int expected = 0;
                    if (visited[nb].compare_exchange_strong(expected, 1,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        next_frontier[next_size.fetch_add(1, std::memory_order_relaxed)] = nb;
                    }
                }
            }
        } else {
            cs_shared = cs;
            frontier_idx.store(0, std::memory_order_relaxed);
            {
                std::unique_lock<std::mutex> lk(mtx);
                mutex_done = 0;
                mutex_phase++;
                cv_work.notify_all();
            }
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_done.wait(lk, [&]{ return mutex_done == NUM_THREADS; });
            }
        }

        int ns = next_size.load(std::memory_order_relaxed);
        for (int i = 0; i < ns; i++) order.push_back(next_frontier[i]);
        std::swap(frontier, next_frontier);
        curr_size = ns;
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        shutdown_flag.store(true, std::memory_order_relaxed);
        mutex_phase++;
        cv_work.notify_all();
    }
    for (auto& t : threads) t.join();

    // OUTPUT
    for (int v : order) std::cout << v << "\n";
    return 0;
}
