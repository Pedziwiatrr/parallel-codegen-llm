#include <iostream>
#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <algorithm> // For std::sort
#include <memory>    // For std::unique_ptr

// Global variables for shared state
// Adjacency list - read-only after initialization
std::vector<std::vector<int>> adj;

// Visited array - std::atomic<bool> for thread-safe marking
// Changed from std::vector<std::atomic<bool>> to std::unique_ptr<std::atomic<bool>[]>
// because std::atomic types are not copyable/movable, which std::vector requires for resize/reallocation.
std::unique_ptr<std::atomic<bool>[]> visited;

// Work queue for BFS
std::queue<int> q;
std::mutex q_mutex;
std::condition_variable cv;

// Count of nodes currently in queue or being processed
// Used for termination detection: BFS is complete when q is empty AND tasks_remaining is 0.
std::atomic<int> tasks_remaining;

// Result storage
std::vector<int> visited_nodes_output;
std::mutex visited_nodes_output_mutex;


void bfs_worker() {
    while (true) {
        int curr = -1; // Node to be processed by this worker
        {
            std::unique_lock<std::mutex> lock(q_mutex);

            // Wait until the queue is not empty OR all tasks are globally processed.
            // If tasks_remaining is 0, it means all reachable nodes have been visited and processed.
            // Use memory_order_acquire to ensure visibility of latest tasks_remaining updates.
            cv.wait(lock, [&]() { return !q.empty() || tasks_remaining.load(std::memory_order_acquire) == 0; });

            // If tasks_remaining is 0 and the queue is empty, BFS is truly complete.
            // Re-check after waking up. Use memory_order_acquire.
            if (q.empty() && tasks_remaining.load(std::memory_order_acquire) == 0) {
                // No more work, signal all other waiting threads to terminate as well.
                cv.notify_all(); // Important: must notify all, otherwise some threads might remain stuck
                break; // Exit worker loop
            }

            // At this point, the queue must not be empty (due to the wait condition).
            // Take a node from the queue to process.
            curr = q.front();
            q.pop();
            
            // Decrement tasks_remaining as this node is now being processed.
            // Use memory_order_release to ensure prior changes are visible before decrement.
            tasks_remaining.fetch_sub(1, std::memory_order_release); 
        } // The unique_lock `lock` is released here, releasing `q_mutex`.

        // Add the current node to the global list of visited nodes.
        {
            std::lock_guard<std::mutex> lock(visited_nodes_output_mutex);
            visited_nodes_output.push_back(curr);
        }

        // Process neighbors of the current node.
        // Access adj outside the q_mutex lock. adj is read-only after initialization.
        for (int nb : adj[curr]) {
            bool expected = false;
            // Atomically check if 'nb' was visited. If not, mark it true and enqueue it.
            // compare_exchange_strong returns true if `visited[nb]` was `false` and was successfully set to `true`.
            if (visited[nb].compare_exchange_strong(expected, true, std::memory_order_acq_rel, std::memory_order_acquire)) {
                // If successfully marked as visited, add to the shared queue.
                {
                    std::lock_guard<std::mutex> lock(q_mutex);
                    q.push(nb);
                    // Increment because we added a new node that needs processing.
                    // Use memory_order_release to ensure this increment is visible to other threads.
                    tasks_remaining.fetch_add(1, std::memory_order_release); 
                } // The lock_guard `lock` is released here, releasing `q_mutex`.
                cv.notify_one(); // Notify one waiting thread that new work is available.
            }
        }
    }
}

int main() {
    // Optimize C++ standard streams for faster I/O.
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int N, M;
    std::cin >> N >> M;

    adj.resize(N);
    // Allocate visited array using std::unique_ptr.
    // std::atomic<bool> elements are default-initialized to false.
    visited = std::make_unique<std::atomic<bool>[]>(N); 

    // Read graph edges and build adjacency list.
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    // Start BFS from vertex 0.
    // Mark vertex 0 as visited and push it to the queue.
    // Use memory_order_release to ensure this write is visible to worker threads.
    visited[0].store(true, std::memory_order_release); 
    {
        std::lock_guard<std::mutex> lock(q_mutex);
        q.push(0);
        // Initialize tasks_remaining for the starting node.
        // Use memory_order_release to ensure this write is visible to worker threads.
        tasks_remaining.store(1, std::memory_order_release); 
    }

    // Determine the number of worker threads to create.
    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) { // Fallback if hardware_concurrency() returns 0.
        num_threads = 2;    // Default to 2 threads as a reasonable minimum.
    }
    num_threads = std::max(1u, num_threads); // Ensure at least one thread.

    // Create and launch worker threads.
    std::vector<std::thread> workers;
    workers.reserve(num_threads); // Pre-allocate memory for threads for efficiency.
    for (unsigned int i = 0; i < num_threads; ++i) {
        workers.emplace_back(bfs_worker);
    }

    // Notify all worker threads initially to start processing the first node(s).
    // This is important because tasks_remaining might be 1 but q_mutex was held
    // when threads started, and they went to sleep without seeing the initial state.
    cv.notify_all();

    // Wait for all worker threads to complete their execution.
    for (std::thread& worker : workers) {
        worker.join();
    }

    // Output all visited nodes.
    // Sorting them for deterministic output, although the problem states order doesn't matter.
    std::sort(visited_nodes_output.begin(), visited_nodes_output.end());
    for (int node : visited_nodes_output) {
        std::cout << node << "\n";
    }

    return 0;
}
