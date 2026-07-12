#include <iostream>
#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <numeric> // For std::iota if needed, not here.
#include <chrono>  // BENCH
#include <cstdio>  // BENCH

// A simple thread-safe queue for BFS work items.
// Uses a mutex for synchronization. This version does not block on empty.
template <typename T>
class ConcurrentQueue {
private:
    std::queue<T> q;
    mutable std::mutex mtx; // mutable for const methods that need to lock

public:
    // Pushes an item to the queue.
    void push(T item) {
        std::lock_guard<std::mutex> lock(mtx);
        q.push(item);
    }

    // Tries to pop an item from the queue without blocking.
    // Returns true if an item was successfully popped, false if the queue was empty.
    bool try_pop(T& item) {
        std::lock_guard<std::mutex> lock(mtx);
        if (q.empty()) {
            return false;
        }
        item = q.front();
        q.pop();
        return true;
    }

    // Checks if the queue is empty.
    bool empty() const {
        std::lock_guard<std::mutex> lock(mtx);
        return q.empty();
    }
};

// Worker function for parallel BFS.
void bfs_worker(
    const std::vector<std::vector<int>>& adj_ref,          // Adjacency list (read-only)
    std::vector<std::atomic<bool>>& visited_ref,           // Visited status of nodes
    ConcurrentQueue<int>& q_ref,                           // Concurrent queue for tasks
    std::atomic<int>& nodes_in_flight_ref,                 // Counter for nodes actively being processed
    std::mutex& termination_mtx_ref,                       // Mutex for termination condition variable
    std::condition_variable& termination_cv_ref            // Condition variable for termination
) {
    int current_node;
    while (true) {
        if (q_ref.try_pop(current_node)) {
            // Successfully popped a node. Increment active processing count.
            // Relaxed memory order is sufficient for the increment itself.
            nodes_in_flight_ref.fetch_add(1, std::memory_order_relaxed);

            // Process neighbors of the current node.
            for (int neighbor : adj_ref[current_node]) {
                bool expected = false;
                // Atomically check if neighbor is visited and mark it if not.
                // If it was not visited (expected == false), mark it true and push to queue.
                // Using relaxed memory order for visited atomic operations as overall synchronization
                // is managed by nodes_in_flight and the queue.
                if (visited_ref[neighbor].compare_exchange_strong(expected, true, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    q_ref.push(neighbor);
                }
            }

            // Finished processing this node. Decrement active processing count.
            // Use memory_order_release to ensure all writes done by this thread for this node
            // (e.g., to visited_ref, or new nodes pushed to q_ref) are visible before decrement
            // to any other thread that performs an acquire load on nodes_in_flight_ref.
            nodes_in_flight_ref.fetch_sub(1, std::memory_order_release);
        } else {
            // Queue is empty. This worker has no immediate tasks.
            // Now, check if the entire BFS is truly complete.
            // This termination check needs to be protected by a mutex to avoid race conditions
            // when checking both q_ref.empty() and nodes_in_flight_ref.
            std::unique_lock<std::mutex> lock(termination_mtx_ref);
            // The BFS is complete if the work queue is empty AND no threads are actively
            // processing nodes that could potentially add new work to the queue.
            if (q_ref.empty() && nodes_in_flight_ref.load(std::memory_order_acquire) == 0) {
                // BFS is truly complete. Notify the main thread (and other workers who might
                // be waiting/yielding) to exit.
                termination_cv_ref.notify_all();
                return; // This worker thread exits.
            }
            lock.unlock(); // Unlock if not terminating to allow other workers to check/progress.

            // If not terminated, yield CPU to other threads for a short duration. Avoid busy-waiting.
            std::this_thread::yield();
        }
    }
}

int main() {
    auto ph_t0 = std::chrono::steady_clock::now(); // BENCH
    // Optimize C++ standard streams for faster input/output.
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int N, M; // N: vertex count, M: edge count
    std::cin >> N >> M;

    // Adjacency list representation of the graph.
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u); // Graph is undirected
    }
    auto ph_t1 = std::chrono::steady_clock::now(); // BENCH

    // Shared state for parallel BFS:
    // 1. Concurrent queue for nodes to be visited.
    ConcurrentQueue<int> work_queue;
    // 2. Visited status of nodes (atomic to allow concurrent updates).
    std::vector<std::atomic<bool>> visited_nodes(N);
    for(int i = 0; i < N; ++i) {
        // Initialize all nodes as not visited. Relaxed memory order is fine here.
        visited_nodes[i].store(false, std::memory_order_relaxed);
    }
    // 3. Counter for nodes currently being processed by workers.
    // This helps in determining if BFS is truly finished (no pending work).
    std::atomic<int> nodes_in_flight = 0;
    // 4. Mutex and condition variable for the main thread to wait for BFS completion.
    std::mutex termination_mtx;
    std::condition_variable termination_cv;

    // Start BFS from vertex 0.
    // Mark 0 as visited and push it to the work queue.
    visited_nodes[0].store(true, std::memory_order_relaxed);
    work_queue.push(0);

    // Determine the number of worker threads to use.
    // std::thread::hardware_concurrency() provides a hint for optimal thread count.
    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 1; // Fallback if hardware_concurrency returns 0.
    if (num_threads > N) num_threads = N; // Don't use more threads than there are nodes.
    if (num_threads < 1) num_threads = 1; // Ensure at least one thread.

    std::vector<std::thread> workers;
    workers.reserve(num_threads); // Pre-allocate space for threads.
    for (unsigned int i = 0; i < num_threads; ++i) {
        // Spawn worker threads, passing references to shared state.
        workers.emplace_back(bfs_worker, std::cref(adj), std::ref(visited_nodes),
                             std::ref(work_queue), std::ref(nodes_in_flight),
                             std::ref(termination_mtx), std::ref(termination_cv));
    }

    // The main thread waits for the BFS to fully complete.
    {
        std::unique_lock<std::mutex> lock(termination_mtx);
        termination_cv.wait(lock, [&]{
            // The BFS is considered done when the work queue is empty AND
            // no worker threads are actively processing nodes.
            // std::memory_order_acquire for nodes_in_flight_ref ensures visibility of all
            // preceding release operations by workers.
            return work_queue.empty() && nodes_in_flight.load(std::memory_order_acquire) == 0;
        });
    }

    // Join all worker threads. They will have exited their loops after the termination signal
    // (triggered by `termination_cv.notify_all()`).
    for (auto& t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }

    // Output all visited vertices.
    // The problem statement clarifies that the order does not matter.
    auto ph_t2 = std::chrono::steady_clock::now(); // BENCH
    for (int i = 0; i < N; ++i) {
        if (visited_nodes[i].load(std::memory_order_relaxed)) {
            std::cout << i << "\n";
        }
    }

    std::cout.flush(); // BENCH
    auto ph_t3 = std::chrono::steady_clock::now(); // BENCH
    std::fprintf(stderr, "PHASE_PARSE_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t1 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_TOTAL_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_BFS_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t2 - ph_t1).count()); // BENCH
    std::fprintf(stderr, "PHASE_PRINT_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t2).count()); // BENCH
    return 0;
}
