#include <iostream>
#include <vector>
#include <queue>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <cstring>

static const int NUM_THREADS = 16;
static const int SERIAL_THRESHOLD = 1024;

// Thread pool with barrier-based synchronization
struct ThreadPool {
    int nthreads;
    std::vector<std::thread> workers;
    
    // Task function for current phase
    std::function<void(int)> task;
    
    // Barrier state
    std::atomic<int> arrive_count{0};
    std::atomic<int> release_count{0};
    std::atomic<int> phase{0};
    
    // Control
    std::atomic<bool> shutdown{false};
    
    // For waking workers: spin-based on phase
    // Workers spin on 'phase' to detect new work
    // Main thread increments phase to signal work
    
    std::atomic<int> worker_phase{0}; // workers wait for this to change
    std::atomic<int> done_count{0};   // how many workers finished current task
    
    void start(int n) {
        nthreads = n;
        workers.reserve(n - 1);
        for (int i = 1; i < n; i++) {
            workers.emplace_back([this, i]() {
                int my_phase = 0;
                while (true) {
                    // Spin wait for new phase
                    int p;
                    while ((p = worker_phase.load(std::memory_order_acquire)) == my_phase) {
                        // spin
                        std::this_thread::yield();
                    }
                    my_phase = p;
                    if (shutdown.load(std::memory_order_relaxed)) break;
                    task(i);
                    done_count.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }
    
    void run(std::function<void(int)> f) {
        task = std::move(f);
        done_count.store(0, std::memory_order_relaxed);
        // Signal workers
        worker_phase.fetch_add(1, std::memory_order_release);
        // Main thread does tid=0
        task(0);
        // Wait for all workers
        while (done_count.load(std::memory_order_acquire) < nthreads - 1) {
            std::this_thread::yield();
        }
    }
    
    void stop() {
        shutdown.store(true, std::memory_order_relaxed);
        worker_phase.fetch_add(1, std::memory_order_release);
        for (auto& w : workers) w.join();
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    
    int N, M;
    std::cin >> N >> M;
    
    // CSR graph
    std::vector<int> deg(N, 0);
    std::vector<std::pair<int,int>> edges(M);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        edges[i] = {u, v};
        deg[u]++;
        deg[v]++;
    }
    std::vector<int> start_csr(N + 1, 0);
    for (int i = 0; i < N; i++) start_csr[i+1] = start_csr[i] + deg[i];
    std::vector<int> adj(start_csr[N]);
    std::vector<int> pos(N, 0);
    for (auto& [u, v] : edges) {
        adj[start_csr[u] + pos[u]++] = v;
        adj[start_csr[v] + pos[v]++] = u;
    }
    edges.clear();
    pos.clear();
    
    // Visited array: use atomic bytes
    std::vector<std::atomic<uint8_t>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(0, std::memory_order_relaxed);
    
    // Frontiers
    std::vector<int> frontier(N);
    std::vector<int> next_frontier(N);
    std::atomic<int> frontier_size{0};
    std::atomic<int> next_size{0};
    
    // Result
    std::vector<int> order;
    order.reserve(N);
    
    // Start BFS from vertex 0
    if (N == 0) {
        // OUTPUT
        return 0;
    }
    
    visited[0].store(1, std::memory_order_relaxed);
    frontier[0] = 0;
    int cur_frontier_size = 1;
    
    ThreadPool pool;
    int nthreads = NUM_THREADS;
    pool.start(nthreads);
    
    while (cur_frontier_size > 0) {
        // Add current frontier to order
        for (int i = 0; i < cur_frontier_size; i++) {
            order.push_back(frontier[i]);
        }
        
        next_size.store(0, std::memory_order_relaxed);
        
        if (cur_frontier_size <= SERIAL_THRESHOLD) {
            // Serial processing
            int ns = 0;
            for (int i = 0; i < cur_frontier_size; i++) {
                int u = frontier[i];
                for (int j = start_csr[u]; j < start_csr[u+1]; j++) {
                    int nb = adj[j];
                    uint8_t expected = 0;
                    if (visited[nb].compare_exchange_strong(expected, 1,
                            std::memory_order_relaxed, std::memory_order_relaxed)) {
                        next_frontier[ns++] = nb;
                    }
                }
            }
            cur_frontier_size = ns;
            std::swap(frontier, next_frontier);
        } else {
            // Parallel processing
            int cfs = cur_frontier_size;
            const int* cur_front = frontier.data();
            int* nxt_front = next_frontier.data();
            const int* csr_start = start_csr.data();
            const int* csr_adj = adj.data();
            
            pool.run([&](int tid) {
                int chunk = (cfs + nthreads - 1) / nthreads;
                int from = tid * chunk;
                int to = from + chunk;
                if (to > cfs) to = cfs;
                
                // Local buffer to reduce atomic contention
                static thread_local std::vector<int> local_buf;
                local_buf.clear();
                
                for (int i = from; i < to; i++) {
                    int u = cur_front[i];
                    int s = csr_start[u], e = csr_start[u+1];
                    for (int j = s; j < e; j++) {
                        int nb = csr_adj[j];
                        uint8_t expected = 0;
                        if (visited[nb].compare_exchange_strong(expected, 1,
                                std::memory_order_relaxed, std::memory_order_relaxed)) {
                            local_buf.push_back(nb);
                        }
                    }
                }
                
                if (!local_buf.empty()) {
                    int block_start = next_size.fetch_add((int)local_buf.size(), std::memory_order_relaxed);
                    for (int i = 0; i < (int)local_buf.size(); i++) {
                        nxt_front[block_start + i] = local_buf[i];
                    }
                }
            });
            
            cur_frontier_size = next_size.load(std::memory_order_relaxed);
            std::swap(frontier, next_frontier);
        }
    }
    
    pool.stop();
    
    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
