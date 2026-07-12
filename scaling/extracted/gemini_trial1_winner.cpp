#include <iostream>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <numeric> 
#include <memory>  
#include <algorithm> // For std::min (though not explicitly used after simplification)

// Global or effectively global state that threads need access to.
std::vector<std::vector<int>> adj;
// Use unique_ptr to manage a dynamically allocated array of atomics for visited status.
std::unique_ptr<std::atomic<bool>[]> visited_array; 
int N_nodes_global; // Store N globally for easy access by worker if needed for bounds checking

std::vector<int> visited_output;         // Collect all visited nodes for final output
std::mutex visited_output_mutex;         // Protects visited_output from concurrent writes

// Function executed by each worker thread for a chunk of the current BFS level,
// or by the main thread for sequential processing.
void process_level_chunk(const std::vector<int>& current_level_chunk, std::vector<int>& next_level_queue_local) {
    for (int curr : current_level_chunk) {
        for (int nb : adj[curr]) {
            // Atomically check if 'nb' was unvisited and mark it as visited.
            // 'exchange(true)' returns the previous value of the atomic boolean.
            // If it was 'false' (unvisited), it means this thread is the first to visit it.
            if (!visited_array[nb].exchange(true)) { 
                // 'nb' was just visited. Add it to this thread's local queue for the next level.
                next_level_queue_local.push_back(nb);

                // Add 'nb' to the global output collection.
                // This requires a mutex as multiple threads might add to visited_output concurrently.
                // Using the mutex consistently, even in the sequential path, ensures safe concurrent access
                // if the structure were ever to change to allow interleaved main/worker writes,
                // and avoids potential TSan warnings.
                std::lock_guard<std::mutex> lock(visited_output_mutex);
                visited_output.push_back(nb);
            }
        }
    }
}

int main() {
    // Optimize C++ standard streams for faster input/output.
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int N_local, M;
    std::cin >> N_local >> M;
    N_nodes_global = N_local; // Store N globally

    adj.resize(N_nodes_global);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        // Basic bounds check for robustness against potential malformed input.
        if (u >= 0 && u < N_nodes_global && v >= 0 && v < N_nodes_global) {
            adj[u].push_back(v);
            adj[v].push_back(u); // Graph is undirected
        }
    }

    // Allocate the array of atomic booleans using unique_ptr.
    // std::atomic<bool> is default-constructed to false, so no explicit initialization loop is needed.
    if (N_nodes_global > 0) {
        visited_array = std::make_unique<std::atomic<bool>[]>(N_nodes_global);
    }

    std::vector<int> current_level_nodes;
    std::vector<int> next_level_nodes_global;

    // Start BFS from vertex 0 if the graph is not empty.
    if (N_nodes_global > 0) {
        visited_array[0].store(true, std::memory_order_relaxed); // Mark start node as visited.
        current_level_nodes.push_back(0); // Add to the current level queue.
        // Add to the final output list. Use mutex for consistency with `process_level_chunk`.
        {
            std::lock_guard<std::mutex> lock(visited_output_mutex);
            visited_output.push_back(0);
        }
    }

    // Determine the number of threads to use based on hardware concurrency.
    int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) { // Fallback if hardware_concurrency returns 0
        num_threads = 1;
    }

    // Main BFS loop: processes the graph level by level.
    while (!current_level_nodes.empty()) {
        next_level_nodes_global.clear(); // Clear for the new level's nodes.

        // Heuristic threshold: if the current level has few nodes, process it sequentially
        // to avoid thread creation/joining overhead, which can be detrimental for sparse levels (e.g., line graph).
        // The value 512 is chosen as a reasonable balance; it can be tuned.
        const int PARALLEL_THRESHOLD_NODES = 512; 
        
        // If the number of nodes in the current level is very small, or if parallelization is effectively disabled
        // (num_threads == 1), or if the total work for the level is below a heuristic threshold,
        // process sequentially in the main thread.
        if (current_level_nodes.size() <= 1 || num_threads == 1 || current_level_nodes.size() < PARALLEL_THRESHOLD_NODES) {
            std::vector<int> temp_next_level_queue;
            process_level_chunk(current_level_nodes, temp_next_level_queue); // Main thread processes all nodes in the current level
            next_level_nodes_global = std::move(temp_next_level_queue);
        } else {
            // Parallel processing path
            std::vector<std::thread> threads;
            // Distribute nodes of the current level into chunks for `num_threads` potential workers.
            std::vector<std::vector<int>> thread_chunks(num_threads);
            std::vector<std::vector<int>> thread_local_next_level_queues(num_threads);

            // Assign nodes from the current level to different thread chunks in a round-robin fashion.
            for (size_t i = 0; i < current_level_nodes.size(); ++i) {
                thread_chunks[i % num_threads].push_back(current_level_nodes[i]);
            }

            // Launch worker threads. Only create a thread if its chunk has work.
            for (int i = 0; i < num_threads; ++i) {
                if (!thread_chunks[i].empty()) {
                    threads.emplace_back(process_level_chunk, std::ref(thread_chunks[i]), std::ref(thread_local_next_level_queues[i]));
                }
            }

            // Wait for all worker threads to complete their tasks for the current level.
            for (auto& t : threads) {
                t.join();
            }

            // After all threads have finished, merge their locally discovered next-level nodes
            // into the global next_level_nodes_global vector.
            for (int i = 0; i < num_threads; ++i) {
                // Insert elements from each thread's local queue. If a chunk was empty and no thread was launched
                // for it, `thread_local_next_level_queues[i]` would be empty, and `insert` would do nothing.
                next_level_nodes_global.insert(next_level_nodes_global.end(),
                                               thread_local_next_level_queues[i].begin(),
                                               thread_local_next_level_queues[i].end());
            }
        }

        // Move the collected next-level nodes to become the current level for the next iteration.
        current_level_nodes = std::move(next_level_nodes_global);
    }

    // Output all collected visited nodes. The order does not matter as per requirements.
    for (int node : visited_output) {
        std::cout << node << "\n";
    }

    return 0;
}
