#include <iostream>
#include <vector>
#include <queue>
#include <random>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <functional>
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

void bfs_worker(const vector<vector<int>>& adj,
                vector<atomic<bool>>& visited,
                vector<int>& res, mutex& res_mutex,
                queue<int>& q, mutex& q_mutex, condition_variable& q_cv,
                atomic<int>& active_tasks_count) {
    while (true) {
        int curr = -1;
        {
            unique_lock<mutex> lock(q_mutex);
            q_cv.wait(lock, [&]{ 
                return !q.empty() || (active_tasks_count.load() == 0 && q.empty()); 
            });
            if (q.empty() && active_tasks_count.load() == 0) {
                q_cv.notify_all(); 
                return;
            }
            curr = q.front();
            q.pop();
        }
        {
            lock_guard<mutex> lock(res_mutex);
            res.push_back(curr);
        }
        for (int x : adj[curr]) {
            bool expected = false;
            if (visited[x].compare_exchange_strong(expected, true)) {
                {
                    lock_guard<mutex> lock(q_mutex);
                    q.push(x);
                }
                active_tasks_count.fetch_add(1); 
                q_cv.notify_one();
            }
        }
        active_tasks_count.fetch_sub(1); 
    }
}

vector<int> bfs_par(vector<vector<int>>& adj) {
    int V = adj.size();
    vector<atomic<bool>> visited(V);
    vector<int> res;
    res.reserve(V);
    mutex res_mutex; 
    queue<int> q;
    mutex q_mutex; 
    condition_variable q_cv; 
    atomic<int> active_tasks_count(0); 
    int src = 0;
    visited[src].store(true);
    {
        lock_guard<mutex> lock(q_mutex);
        q.push(src);
    }
    active_tasks_count.store(1);
    const int num_threads = std::thread::hardware_concurrency();
    vector<thread> workers;
    for (int i = 0; i < num_threads; ++i) {
        workers.emplace_back(bfs_worker, cref(adj), ref(visited), ref(res), ref(res_mutex),
                             ref(q), ref(q_mutex), ref(q_cv), ref(active_tasks_count));
    }
    q_cv.notify_all(); 
    for (thread& t : workers) {
        t.join();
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
        cout << "WYNIKI IDENTYCZNE :) (" << seq_result.size() << " wierzcholkow)\n";
    } else {
        cout << "WYNIKI ROZNE! >:( seq=" << seq_result.size() 
             << " par=" << par_result.size() << "\n";
    }
    return 0;
}