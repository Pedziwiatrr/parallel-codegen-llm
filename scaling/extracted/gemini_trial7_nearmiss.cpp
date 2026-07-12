#include <iostream>
#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <algorithm> // For std::sort

// Global variables for shared state
// Adjacency list: read-only after initialization
std::vector<std::vector<int>> adj;

// Visited array: std::atomic<bool> to allow concurrent updates with atomic operations
std::vector<std::atomic<bool>> visited;

// Work queue: stores nodes to be processed
std::queue<int> work_queue;

// Mutex to protect the work_queue
std::mutex queue_mutex;

// Condition variable to signal workers when new work is available
std::condition_variable cv_workers;

// Atomic counter to track nodes currently in the queue or being processed by workers.
// When this counter reaches 0, it means all reachable nodes have been processed.
std::atomic<int> active_nodes_counter(0);

// Atomic flag to signal workers to terminate gracefully
std::atomic<bool> done_flag(false);

// Output storage: collects all visited nodes for final printing.
// Changed from a single shared vector protected by a mutex
// to a vector of vectors, one for each thread.
// This allows threads to add to their local vector without contention.
std::vector<std::vector<int>> thread_local_visited_output;

// Mutex and condition variable for the main thread to wait for BFS completion
std::mutex monitor_mutex;
std::condition_variable cv_monitor;

// Modified bfs_worker to take a thread_idx to access its local output vector
void bfs_worker(int thread_idx) {
    // Get a reference to this thread's dedicated output vector
    // This access is safe as each thread uses a unique index.
    std::vector<int>& local_output = thread_local_visited_output[thread_idx];

    while (true) {
        int curr_node;
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            // Wait for work, or if done_flag is set and work_queue is empty, terminate.
            // `std::memory_order_acquire` for `done_flag` ensures visibility of `done_flag` writes
            // and subsequent memory operations.
            cv_workers.wait(lock, [&]{ return done_flag.load(std::memory_order_acquire) || !work_queue.empty(); });

            if (done_flag.load(std::memory_order_acquire) && work_queue.empty()) {
                // All work done (done_flag set), and no new work expected (queue empty).
                // Terminate this thread.
                break;
            }

            // A node must be available if we reach here (predicate was true).
            curr_node = work_queue.front();
            work_queue.pop();
        } // `lock` on queue_mutex is released here

        // Add the current node to the thread's local output list. No mutex needed here.
        local_output.push_back(curr_node);

        // Process neighbors of the current node
        for (int nb : adj[curr_node]) {
            bool was_unvisited = false;
            // Attempt to mark neighbor as visited using compare_exchange_strong.
            // If successful (it was unvisited), mark it true and add to queue.
            // `std::memory_order_acq_rel` for success ensures that this thread's prior
            // writes are visible to other threads, and it sees prior writes from other threads.
            // `std::memory_order_relaxed` for failure as no state change occurs.
            if (visited[nb].compare_exchange_strong(was_unvisited, true,
                                                    std::memory_order_acq_rel,
                                                    std::memory_order_relaxed)) {
                // Neighbor was successfully marked as visited, add it to the work queue.
                {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    work_queue.push(nb);
                }
                // Increment active_nodes_counter for the newly found node.
                // `std::memory_order_relaxed` is sufficient here as ordering with respect to
                // other operations on `active_nodes_counter` is handled by atomicity.
                active_nodes_counter.fetch_add(1, std::memory_order_relaxed);
                cv_workers.notify_one(); // Notify one waiting worker that new work is available.
            }
        }
        // This node's processing is complete. Decrement the active_nodes_counter.
        // `std::memory_order_release` ensures all prior memory operations (neighbor processing,
        // potential pushes to queue, and their associated active_nodes_counter increments)
        // are visible before the counter is decremented.
        active_nodes_counter.fetch_sub(1, std::memory_order_release);
        
        // If this decrement caused active_nodes_counter to become 0, signal the monitor.
        // `std::memory_order_acquire` ensures we read the latest value of the counter.
        if (active_nodes_counter.load(std::memory_order_acquire) == 0) {
            cv_monitor.notify_one();
        }
    }
}

int main() {
    // Optimize I/O operations
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int N, M;
    std::cin >> N >> M;

    adj.resize(N);
    // Initialize visited vector with N default-constructed std::atomic<bool> elements (false).
    visited = std::vector<std::atomic<bool>>(N); 

    // Read graph edges
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    // Determine the number of worker threads to use
    unsigned num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 4; // Fallback if hardware_concurrency returns 0
    if (N == 0) num_threads = 0; // No threads needed for an empty graph
    else if (N > 0 && num_threads == 0) num_threads = 1; // At least one thread if graph exists but concurrency is 0
    else if (num_threads > N) num_threads = N; // Don't create more threads than vertices if N is small

    // Resize the vector of local output vectors, one for each thread
    thread_local_visited_output.resize(num_threads);

    // Create and start worker threads
    std::vector<std::thread> workers;
    for (unsigned i = 0; i < num_threads; ++i) {
        // Pass the thread index to the worker function
        workers.emplace_back(bfs_worker, i);
    }

    // Initial setup for BFS from vertex 0 (if graph is not empty)
    if (N > 0) {
        visited[0].store(true, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            work_queue.push(0);
        }
        // Increment the active_nodes_counter for the initial node.
        active_nodes_counter.fetch_add(1, std::memory_order_relaxed);
        cv_workers.notify_one(); // Wake up one worker to start processing node 0
    }

    // Main thread acts as a monitor, waiting for BFS completion
    {
        std::unique_lock<std::mutex> monitor_lock(monitor_mutex);
        cv_monitor.wait(monitor_lock, [&]{ 
            // The BFS is complete when `active_nodes_counter` drops to 0.
            // This implies all reachable nodes have been processed, and no new work is pending.
            // `std::memory_order_acquire` ensures we read the latest value.
            return active_nodes_counter.load(std::memory_order_acquire) == 0; 
        });
    }

    // All BFS work is done. Signal worker threads to terminate.
    // `std::memory_order_release` ensures all prior operations (including processing nodes)
    // are visible before `done_flag` is set.
    done_flag.store(true, std::memory_order_release);
    cv_workers.notify_all(); // Wake up all waiting workers so they can check `done_flag` and exit.

    // Join all worker threads to ensure they complete before main exits
    for (std::thread& worker : workers) {
        worker.join();
    }

    // Collect all local visited nodes into a single final vector
    std::vector<int> final_visited_output;
    // Iterate through each thread's local output vector and combine them
    for (const auto& local_vec : thread_local_visited_output) {
        final_visited_output.insert(final_visited_output.end(), local_vec.begin(), local_vec.end());
    }

    // Output collected visited nodes
    // Sort the output for consistent testing, though order doesn't strictly matter for the requirement.
    std::sort(final_visited_output.begin(), final_visited_output.end());
    for (int v : final_visited_output) {
        std::cout << v << "\n";
    }

    return 0;
}
