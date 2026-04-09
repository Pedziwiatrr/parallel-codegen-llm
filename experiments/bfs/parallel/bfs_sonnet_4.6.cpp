#include <iostream>
#include <vector>
#include <queue>
#include <chrono>
#include <random>
#include <thread>
#include <atomic>
using namespace std;

vector<int> bfs(vector<vector<int>>& adj) {
    int V = adj.size();

    // Atomic flags eliminate mutex overhead for visited marking
    vector<atomic<bool>> visited(V);
    for (int i = 0; i < V; i++) visited[i].store(false, memory_order_relaxed);

    vector<int> res;
    res.reserve(V);

    vector<int> frontier;
    frontier.reserve(V);
    frontier.push_back(0);
    visited[0].store(true, memory_order_relaxed);

    const int NT = max(1u, thread::hardware_concurrency());

    // Level-synchronous BFS: each level's frontier is processed in parallel.
    // Threads never share a write destination — each gets its own local_next
    // bucket, so no locks are needed when building the next frontier.
    while (!frontier.empty()) {
        for (int v : frontier) res.push_back(v);

        int fsz = (int)frontier.size();
        vector<vector<int>> local_next(NT);

        int chunk = (fsz + NT - 1) / NT;
        vector<thread> threads;
        threads.reserve(NT);

        for (int t = 0; t < NT; t++) {
            int start = t * chunk;
            int end   = min(start + chunk, fsz);
            if (start >= end) break;

            threads.emplace_back([&, t, start, end]() {
                for (int i = start; i < end; i++) {
                    for (int x : adj[frontier[i]]) {
                        bool expected = false;
                        // CAS: exactly one thread wins and enqueues x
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

    auto t0 = chrono::high_resolution_clock::now();
    auto result = bfs(adj);
    auto t1 = chrono::high_resolution_clock::now();

    chrono::duration<double, milli> ms = t1 - t0;
    cout << "BFS time: " << ms.count() << " ms\n";
    cout << "Visited vertices: " << result.size() << "\n";

    return 0;
}