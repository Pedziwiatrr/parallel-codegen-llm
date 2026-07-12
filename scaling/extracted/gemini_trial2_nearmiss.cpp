#include <iostream>
#include <vector>
#include <deque>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <algorithm>

// Worker function for the parallel BFS
void bfs_worker(
    const std::vector<std::vector<int>>& adj,
    std::vector<std::atomic<bool>>& visited,
    std::deque<int>& q_mt, // Thread-safe queue
    std::mutex& queue_mutex,
    std::condition_variable& cv_has_work,
    std::atomic<int>& active_nodes_count, // Tracks nodes in queue + nodes being processed
    std::vector<int>& result_nodes,        // Collects all visited nodes for output
    std::mutex& result_mutex               // Protects result_nodes
) {
    while (true) {
        int curr_node;
        { // Scope for the unique_lock
            std::unique_lock<std::mutex> lock(queue_mutex);

            // Wait until there's work in the queue OR no work left at all (active_nodes_count == 0)
            cv_has_work.wait(lock, [&]{
                // If the queue is not empty, there's work.
                // If active_nodes_count is 0, it means all work has been processed and no new work will be added.
                return !q_mt.empty() || active_nodes_count.load(std::memory_order_relaxed) == 0;
            });

            // Check for global termination after waking up
            // If active_nodes_count is 0, all work is done. q_mt should also be empty.
            if (active_nodes_count.load(std::memory_order_relaxed) == 0 && q_mt.empty()) {
                cv_has_work.notify_all(); // Notify all other threads to terminate as well
                return;
            }

            // Get work from the queue
            curr_node = q_mt.front();
            q_mt.pop_front();
            
            // active_nodes_count is NOT modified here. This node is still 'active'
            // and contributing to the count until its processing (including adding its
            // neighbors) is complete.
        } // Lock is released here, allowing other threads to access the queue

        // Process neighbors of curr_node
        for (int neighbor : adj[curr_node]) {
            // Atomically set visited[neighbor] to true and get its old value.
            bool was_visited = visited[neighbor].exchange(true, std::memory_order_acq_rel);
            
            if (!was_visited) {
                // Neighbor was not visited, add it to the result list and the work queue.
                {
                    std::lock_guard<std::mutex> result_lock(result_mutex);
                    result_nodes.push_back(neighbor);
                }

                {
                    std::lock_guard<std::mutex> lock(queue_mutex); // Re-acquire lock to push to queue
                    q_mt.push_back(neighbor);
                    active_nodes_count.fetch_add(1, std::memory_order_relaxed); // Increment count for new work
                }
                cv_has_work.notify_one(); // Notify one waiting thread that new work is available
            }
        }
        
        // This thread has finished processing curr_node and all its neighbors.
        // Decrement the active_nodes_count. Using memory_order_release to ensure
        // all writes made during this node's processing are visible before the count is reduced.
        active_nodes_count.fetch_sub(1, std::memory_order_release);

        // If this decrement causes active_nodes_count to become 0, it signifies
        // potential global termination. Notify all waiting threads to re-evaluate.
        if (active_nodes_count.load(std::memory_order_relaxed) == 0) {
            cv_has_work.notify_all();
        }
    }
}

int main() {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int N, M;
    std::cin >> N >> M;

    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < M; ++i) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    std::vector<std::atomic<bool>> visited(N);
    for(int i = 0; i < N; ++i) {
        visited[i].store(false, std::memory_order_relaxed);
    }

    std::deque<int> q_mt;
    std::mutex queue_mutex;
    std::condition_variable cv_has_work;
    // Counter for all active tasks: nodes in the queue OR nodes being processed by workers.
    // When this count is 0, BFS is complete.
    std::atomic<int> active_nodes_count(0); 

    std::vector<int> result_nodes;
    std::mutex result_mutex;

    // Initialize BFS with starting node 0 (if graph is not empty)
    if (N > 0) {
        visited[0].store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> result_lock(result_mutex);
            result_nodes.push_back(0);
        }
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            q_mt.push_back(0);
            active_nodes_count.fetch_add(1, std::memory_order_relaxed); // Node 0 added to active count
        }
        cv_has_work.notify_one();
    }

    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) {
        num_threads = 4; 
    }

    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (unsigned int i = 0; i < num_threads; ++i) {
        workers.emplace_back(bfs_worker, 
                             std::cref(adj), 
                             std::ref(visited), 
                             std::ref(q_mt), 
                             std::ref(queue_mutex), 
                             std::ref(cv_has_work), 
                             std::ref(active_nodes_count),
                             std::ref(result_nodes),
                             std::ref(result_mutex));
    }

    for (std::thread& worker : workers) {
        worker.join();
    }

    for (int node : result_nodes) {
        std::cout << node << "\n";
    }

    return 0;
}
