#include <iostream>
#include <vector>
#include <queue>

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
    std::vector<bool> visited(N, false);
    std::vector<int> order;
    std::queue<int> q;
    visited[0] = true;
    q.push(0);
    while (!q.empty()) {
        int curr = q.front();
        q.pop();
        order.push_back(curr);
        for (int nb : adj[curr]) {
            if (!visited[nb]) {
                visited[nb] = true;
                q.push(nb);
            }
        }
    }
    // OUTPUT
    for (int v : order) {
        std::cout << v << "\n";
    }
    return 0;
}
