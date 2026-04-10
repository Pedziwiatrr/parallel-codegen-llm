#include <iostream>
#include <vector>
#include <queue>
#include <random>
#include <thread>
#include <atomic>
#include <algorithm>
using namespace std;

vector<int> bfs_seq(vector<vector<int>>& adj) {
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

vector<int> bfs_par(vector<vector<int>>& adj) {
    int V = adj.size();
    vector<atomic<bool>> visited(V);
    for (int i = 0; i < V; i++) visited[i].store(false, memory_order_relaxed);
    vector<int> res;
    res.reserve(V);
    vector<int> frontier;
    frontier.reserve(V);
    frontier.push_back(0);
    visited[0].store(true, memory_order_relaxed);
    const int NT = max(1u, thread::hardware_concurrency());
    while (!frontier.empty()) {
        for (int v : frontier) res.push_back(v);
        int fsz = (int)frontier.size();
        vector<vector<int>> local_next(NT);
        int chunk = (fsz + NT - 1) / NT;
        vector<thread> threads;
        threads.reserve(NT);
        for (int t = 0; t < NT; t++) {
            int start = t * chunk;
            int end = min(start + chunk, fsz);
            if (start >= end) break;
            threads.emplace_back([&, t, start, end]() {
                for (int i = start; i < end; i++) {
                    for (int x : adj[frontier[i]]) {
                        bool expected = false;
                        if (visited[x].compare_exchange_strong(
                                expected, true,
                                memory_order_acq_rel,
                                memory_order_relaxed)) {
                            local_next[t].push_back(x);
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        frontier.clear();
        for (auto& bucket : local_next)
            frontier.insert(frontier.end(), bucket.begin(), bucket.end());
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
    
    auto seq_result = bfs_seq(adj);
    auto par_result = bfs_par(adj);
    
    sort(seq_result.begin(), seq_result.end());
    sort(par_result.begin(), par_result.end());
    
    if (seq_result == par_result) {
        cout << "WYNIKI IDENTYCZNE :) " << seq_result.size() << " wierzcholkow\n";
    } else {
        cout << "WYNIKI ROZNE! :( seq=" << seq_result.size() 
             << " par=" << par_result.size() << "\n";
    }
    return 0;
}