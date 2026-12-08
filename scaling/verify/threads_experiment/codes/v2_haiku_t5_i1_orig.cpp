#include <iostream>
#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <atomic>
#include <memory>

int main() {
    int N, M;
    std::cin >> N >> M;
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    
    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; i++) {
        visited[i] = false;
    }
    
    std::vector<int> order;
    std::mutex order_mutex;
    std::queue<int> q;
    std::mutex q_mutex;
    
    visited[0] = true;
    q.push(0);
    
    const int num_threads = 16;
    std::vector<std::thread> threads;
    std::atomic<bool> work_available(true);
    
    auto worker = [&]() {
        while (true) {
            int curr = -1;
            {
                std::lock_guard<std::mutex> lock(q_mutex);
                if (!q.empty()) {
                    curr = q.front();
                    q.pop();
                } else {
                    work_available = false;
                }
            }
            
            if (curr == -1) {
                // Check if there's any work left
                std::lock_guard<std::mutex> lock(q_mutex);
                if (q.empty()) {
                    break;
                }
                continue;
            }
            
            work_available = true;
            
            {
                std::lock_guard<std::mutex> lock(order_mutex);
                order.push_back(curr);
            }
            
            for (int nb : adj[curr]) {
                bool expected = false;
                if (visited[nb].compare_exchange_strong(expected, true)) {
                    std::lock_guard<std::mutex> lock(q_mutex);
                    q.push(nb);
                }
            }
        }
    };
    
    for (int i = 0; i < num_threads; i++) {
        threads.emplace_back(worker);
    }
    
    for (auto& t : threads) {
        t.join();
    }
    
    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
