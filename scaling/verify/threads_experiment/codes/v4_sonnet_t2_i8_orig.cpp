#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <condition_variable>

static const int MAX_THREADS = 16;
static const int BLOCK = 512;
static const int SMALL_FRONTIER = 4096;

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
    std::vector<int> csr_start(N + 1, 0);
    for (int i = 0; i < N; i++) csr_start[i+1] = csr_start[i] + deg[i];
    std::vector<int> adj_list(2 * M);
    std::vector<int> pos2(N, 0);
    for (auto& [u, v] : edges) {
        adj_list[csr_start[u] + pos2[u]++] = v;
        adj_list[csr_start[v] + pos2[v]++] = u;
    }
    edges.clear(); pos2.clear();

    int num_threads = MAX_THREADS;

    std::vector<std::atomic<uint8_t>> avisited(N);
    for (int i = 0; i < N; i++) avisited[i].store(0, std::memory_order_relaxed);

    std::vector<int> frontier(N), next_frontier(N);
    std::vector<int> order;
    order.reserve(N);

    std::vector<std::vector<int>> local_next(num_threads);
    for (int i = 0; i < num_threads; i++) local_next[i].reserve(1 << 18);

    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    int task_epoch = 0;
    int done_count = 0;
    bool shutdown = false;
    std::atomic<int> frontier_idx{0};
    std::atomic<int> frontier_size_atom{0};

    std::vector<std::thread> workers;
    workers.reserve(num_threads - 1);
    for (int t = 1; t < num_threads; t++) {
        workers.emplace_back([&, t]() {
            int seen = 0;
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_work.wait(lk, [&]{ return task_epoch != seen || shutdown; });
                    if (shutdown) return;
                    seen = task_epoch;
                }
                auto& lb = local_next[t];
                lb.clear();
                const int fs = frontier_size_atom.load(std::memory_order_relaxed);
                const int* fp = frontier.data();
                while (true) {
                    int base = frontier_idx.fetch_add(BLOCK, std::memory_order_relaxed);
                    if (base >= fs) break;
                    int end = std::min(base + BLOCK, fs);
                    for (int fi = base; fi < end; fi++) {
                        int u = fp[fi];
                        for (int j = csr_start[u]; j < csr_start[u+1]; j++) {
                            int nb = adj_list[j];
                            uint8_t exp = 0;
                            if (avisited[nb].compare_exchange_strong(exp, 1,
                                    std::memory_order_relaxed, std::memory_order_relaxed))
                                lb.push_back(nb);
                        }
                    }
                }
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    done_count++;
                    if (done_count == num_threads - 1)
                        cv_done.notify_one();
                }
            }
        });
    }

    avisited[0].store(1, std::memory_order_relaxed);
    frontier[0] = 0;
    int frontier_size = 1;

    while (frontier_size > 0) {
        for (int i = 0; i < frontier_size; i++) order.push_back(frontier[i]);

        if (frontier_size < SMALL_FRONTIER) {
            int ns = 0;
            for (int i = 0; i < frontier_size; i++) {
                int u = frontier[i];
                for (int j = csr_start[u]; j < csr_start[u+1]; j++) {
                    int nb = adj_list[j];
                    uint8_t exp = 0;
                    if (avisited[nb].compare_exchange_strong(exp, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed))
                        next_frontier[ns++] = nb;
                }
            }
            frontier_size = ns;
            std::swap(frontier, next_frontier);
        } else {
            frontier_size_atom.store(frontier_size, std::memory_order_relaxed);
            frontier_idx.store(0, std::memory_order_relaxed);
            {
                std::unique_lock<std::mutex> lk(mtx);
                done_count = 0;
                task_epoch++;
                cv_work.notify_all();
            }

            auto& lb = local_next[0];
            lb.clear();
            const int fs = frontier_size;
            const int* fp = frontier.data();
            while (true) {
                int base = frontier_idx.fetch_add(BLOCK, std::memory_order_relaxed);
                if (base >= fs) break;
                int end = std::min(base + BLOCK, fs);
                for (int fi = base; fi < end; fi++) {
                    int u = fp[fi];
                    for (int j = csr_start[u]; j < csr_start[u+1]; j++) {
                        int nb = adj_list[j];
                        uint8_t exp = 0;
                        if (avisited[nb].compare_exchange_strong(exp, 1,
                                std::memory_order_relaxed, std::memory_order_relaxed))
                            lb.push_back(nb);
                    }
                }
            }
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_done.wait(lk, [&]{ return done_count == num_threads - 1; });
            }

            int ns = 0;
            for (int t = 0; t < num_threads; t++) {
                auto& buf = local_next[t];
                if (!buf.empty()) {
                    std::memcpy(next_frontier.data() + ns, buf.data(), buf.size() * sizeof(int));
                    ns += (int)buf.size();
                }
            }
            frontier_size = ns;
            std::swap(frontier, next_frontier);
        }
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        shutdown = true;
        cv_work.notify_all();
    }
    for (auto& th : workers) th.join();

    // OUTPUT
    for (int v : order) std::cout << v << "\n";
    return 0;
}
