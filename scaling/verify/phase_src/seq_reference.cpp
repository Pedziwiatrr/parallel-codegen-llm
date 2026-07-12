#include <iostream>
#include <vector>
#include <queue>
#include <chrono>  // BENCH
#include <cstdio>  // BENCH

int main() {
    auto ph_t0 = std::chrono::steady_clock::now(); // BENCH
    int N, M;
    std::cin >> N >> M;
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    auto ph_t1 = std::chrono::steady_clock::now(); // BENCH
    std::vector<bool> visited(N, false);
    std::queue<int> q;
    visited[0] = true;
    q.push(0);
    while (!q.empty()) {
        int curr = q.front();
        q.pop();
        std::cout << curr << "\n";
        for (int nb : adj[curr]) {
            if (!visited[nb]) {
                visited[nb] = true;
                q.push(nb);
            }
        }
    }
    std::cout.flush(); // BENCH
    auto ph_t3 = std::chrono::steady_clock::now(); // BENCH
    std::fprintf(stderr, "PHASE_PARSE_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t1 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_TOTAL_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_BFS_PRINT_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t1).count()); // BENCH
    return 0;
}
