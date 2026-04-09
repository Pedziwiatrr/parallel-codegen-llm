#include <iostream>
#include <vector>
#include <queue>
#include <chrono>
#include <random>

using namespace std;

vector<int> bfs(vector<vector<int>>& adj) {
    int V = adj.size();
    vector<bool> visited(V, false);
    vector<int> res;
    
    queue<int> q;
    
    int src = 0;
    visited[src] = true;
    q.push(src);
    while (!q.empty()) {
        int curr = q.front();
        q.pop();
        res.push_back(curr);
        for (int x : adj[curr]) {
            if (!visited[x]) {
                visited[x] = true;
                q.push(x);
            }
        }
    }
    
    return res;
}

int main() {
    const int V = 100000;
    vector<vector<int>> adj(V);
    
    mt19937 rng(67);
    uniform_int_distribution<int> dist(0, V - 1);
    for (int i = 0; i < V; i++) {
        for (int j = 0; j < 8; j++) {
            int target = dist(rng);
            if (target != i) {
                adj[i].push_back(target);
                adj[target].push_back(i);
            }
        }
    }
    
    auto t0 = chrono::high_resolution_clock::now();
    auto result = bfs(adj);
    auto t1 = chrono::high_resolution_clock::now();
    
    chrono::duration<double, milli> ms = t1 - t0;
    cout << "BFS time: " << ms.count() << " ms\n";
    cout << "Visited vertices: " << result.size() << "\n";
    
    return 0;
}