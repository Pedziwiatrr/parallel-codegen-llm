#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <functional>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <condition_variable>

static const int NUM_THREADS = 16;
static const long long PAR_EDGE_THRESHOLD = 50000;

struct ThreadPool {
    int n;
    std::atomic<int> work_phase{0};
    std::atomic<int> done_count{0};
    bool shutdown_flag{false};
    std::vector<std::thread> workers;
    std::function<void(int)> task;
    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    int trigger_phase{0};

    void worker_func(int tid) {
        int last_phase = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]{ return trigger_phase != last_phase || shutdown_flag; });
                last_phase = trigger_phase;
            }
            if (shutdown_flag) return;
            task(tid);
            int dc = done_count.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (dc == n - 1) cv_done.notify_one();
        }
    }

    ThreadPool(int n) : n(n) {
        workers.reserve(n - 1);
        for (int i = 1; i < n; i++)
            workers.emplace_back(&ThreadPool::worker_func, this, i);
    }

    void run(std::function<void(int)> f) {
        task = std::move(f);
        done_count.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mtx);
            trigger_phase++;
        }
        cv_work.notify_all();
        task(0);
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]{ return done_count.load(std::memory_order_acquire) == n - 1; });
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            shutdown_flag = true;
            trigger_phase++;
        }
        cv_work.notify_all();
        for (auto& t : workers) t.join();
    }
};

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
    std::vector<int> start(N+1, 0);
    for (int i = 0; i < N; i++) start[i+1] = start[i] + deg[i];
    std::vector<int> adj_list(start[N]);
    std::vector<int> pos(N, 0);
    for (auto& [u,v] : edges) {
        adj_list[start[u] + pos[u]++] = v;
        adj_list[start[v] + pos[v]++] = u;
    }

    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);

    std::vector<int> frontier(N), next_frontier(N);
    int frontier_size = 1;
    frontier[0] = 0;
    visited[0].store(1, std::memory_order_relaxed);

    std::vector<int> order;
    order.reserve(N);

    std::vector<std::vector<int>> local_bufs(NUM_THREADS);
    for (auto& b : local_bufs) b.reserve(1 << 16);

    ThreadPool pool(NUM_THREADS);

    while (frontier_size > 0) {
        for (int i = 0; i < frontier_size; i++) order.push_back(frontier[i]);

        int fs = frontier_size;
        const int* fr = frontier.data();
        int* nf = next_frontier.data();
        const int* st = start.data();
        const int* ad = adj_list.data();

        long long edge_count = 0;
        for (int i = 0; i < fs; i++) edge_count += st[fr[i]+1] - st[fr[i]];

        if (edge_count < PAR_EDGE_THRESHOLD) {
            int ns = 0;
            for (int i = 0; i < fs; i++) {
                int u = fr[i];
                for (int j = st[u]; j < st[u+1]; j++) {
                    int v = ad[j];
                    uint8_t exp = 0;
                    if (visited[v].compare_exchange_strong(exp, 1, std::memory_order_relaxed))
                        nf[ns++] = v;
                }
            }
            frontier_size = ns;
        } else {
            for (int t = 0; t < NUM_THREADS; t++) local_bufs[t].clear();

            pool.run([&](int tid) {
                int block = (fs + NUM_THREADS - 1) / NUM_THREADS;
                int bstart = tid * block;
                int bend = std::min(bstart + block, fs);
                auto& lb = local_bufs[tid];
                for (int i = bstart; i < bend; i++) {
                    int u = fr[i];
                    for (int j = st[u]; j < st[u+1]; j++) {
                        int v = ad[j];
                        uint8_t exp = 0;
                        if (visited[v].compare_exchange_strong(exp, 1, std::memory_order_relaxed))
                            lb.push_back(v);
                    }
                }
            });

            int ns = 0;
            for (int t = 0; t < NUM_THREADS; t++) {
                std::memcpy(nf + ns, local_bufs[t].data(), local_bufs[t].size() * sizeof(int));
                ns += local_bufs[t].size();
            }
            frontier_size = ns;
        }
        std::memcpy(frontier.data(), next_frontier.data(), frontier_size * sizeof(int));
    }

    // OUTPUT
    for (int v : order) std::cout << v << "\n";
    return 0;
}
