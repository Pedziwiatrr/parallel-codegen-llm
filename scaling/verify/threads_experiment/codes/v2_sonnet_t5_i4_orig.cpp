#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <queue>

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

    const int NUM_THREADS = 16;
    const int PAR_THRESHOLD = 1024;

    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; i++) visited[i].store(false, std::memory_order_relaxed);

    std::vector<int> order;
    order.reserve(N);

    std::vector<int> frontier;
    frontier.reserve(N);

    visited[0].store(true, std::memory_order_relaxed);
    frontier.push_back(0);

    std::vector<std::vector<int>> local_next(NUM_THREADS);
    for (auto& v : local_next) v.reserve(1 << 16);

    std::mutex mtx;
    std::condition_variable cv_workers, cv_main;
    int phase = 0;
    int workers_done = 0;
    bool done = false;
    int fsize = 0;
    const int* frontier_ptr = nullptr;

    std::vector<std::thread> threads(NUM_THREADS);
    for (int t = 0; t < NUM_THREADS; t++) {
        threads[t] = std::thread([&, t]() {
            int my_phase = 0;
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_workers.wait(lk, [&]{ return phase > my_phase || done; });
                    if (done) break;
                    my_phase = phase;
                }

                int fs = fsize;
                const int* fp = frontier_ptr;
                int chunk = (fs + NUM_THREADS - 1) / NUM_THREADS;
                int start = t * chunk;
                int end = std::min(start + chunk, fs);
                auto& my_next = local_next[t];

                for (int i = start; i < end; i++) {
                    int curr = fp[i];
                    for (int nb : adj[curr]) {
                        bool expected = false;
                        if (visited[nb].compare_exchange_strong(expected, true,
                                std::memory_order_acq_rel, std::memory_order_relaxed)) {
                            my_next.push_back(nb);
                        }
                    }
                }

                {
                    std::unique_lock<std::mutex> lk(mtx);
                    workers_done++;
                    if (workers_done == NUM_THREADS) {
                        cv_main.notify_one();
                    }
                }
            }
        });
    }

    // Sequential BFS queue for small frontiers
    std::queue<int> seq_queue;

    while (!frontier.empty()) {
        if ((int)frontier.size() < PAR_THRESHOLD) {
            // Sequential processing
            for (int v : frontier) {
                order.push_back(v);
                for (int nb : adj[v]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        seq_queue.push(nb);
                    }
                }
            }
            frontier.clear();
            // Continue sequential BFS until frontier is large enough
            while (!seq_queue.empty()) {
                int curr = seq_queue.front();
                seq_queue.pop();
                order.push_back(curr);
                bool grew = false;
                for (int nb : adj[curr]) {
                    bool expected = false;
                    if (visited[nb].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        frontier.push_back(nb);
                        grew = true;
                    }
                }
                if (!grew && seq_queue.empty() && (int)frontier.size() >= PAR_THRESHOLD) {
                    break;
                }
                if ((int)frontier.size() >= PAR_THRESHOLD && seq_queue.empty()) {
                    break;
                }
                if (!seq_queue.empty() && (int)frontier.size() >= PAR_THRESHOLD) {
                    // drain remaining seq_queue into frontier for parallel
                    while (!seq_queue.empty()) {
                        frontier.push_back(seq_queue.front());
                        seq_queue.pop();
                    }
                    break;
                }
            }
            // If frontier is still small, keep going sequentially next iteration
        } else {
            // Parallel processing
            for (int v : frontier) order.push_back(v);
            int fs = (int)frontier.size();
            for (auto& ln : local_next) ln.clear();

            {
                std::unique_lock<std::mutex> lk(mtx);
                fsize = fs;
                frontier_ptr = frontier.data();
                workers_done = 0;
                phase++;
                cv_workers.notify_all();
            }

            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_main.wait(lk, [&]{ return workers_done == NUM_THREADS; });
            }

            frontier.clear();
            for (auto& ln : local_next) {
                frontier.insert(frontier.end(), ln.begin(), ln.end());
            }
        }
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        done = true;
        cv_workers.notify_all();
    }

    for (auto& t : threads) t.join();

    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
