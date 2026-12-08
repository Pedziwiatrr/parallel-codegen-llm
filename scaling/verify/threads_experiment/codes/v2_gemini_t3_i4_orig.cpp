#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm> // For std::min
#include <memory>    // For std::unique_ptr
#include <iterator>  // For std::make_move_iterator

// Adjacency list and visited array need to be accessible by all threads.
std::vector<std::vector<int>> adj_global;

// The global visited array is now a unique_ptr to a vector of atomic bools.
// This allows deferred construction after N is known and avoids std::vector's resize issues with std::atomic.
std::unique_ptr<std::vector<std::atomic<bool>>> visited_global_ptr;

int main() {
    // Optimize C++ standard streams for faster input/output.
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int N, M;
    std::cin >> N >> M;

    // Resize adjacency list.
    adj_global.resize(N);
    
    // Initialize visited_global_ptr after N is known.
    // Use new and std::unique_ptr constructor for C++11 compatibility.
    visited_global_ptr = std::unique_ptr<std::vector<std::atomic<bool>>>(new std::vector<std::atomic<bool>>(N));
    // The vector is constructed with N default-initialized std::atomic<bool> objects (all false).

    // Read graph edges and build adjacency list.
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj_global[u].push_back(v);
        adj_global[v].push_back(u);
    }

    std::vector<int> current_level_nodes; // Nodes to be processed in the current level.

    // Start BFS from vertex 0, if N > 0.
    if (N > 0) {
        // Atomically mark vertex 0 as visited.
        // If exchange returns false, it means it was previously unvisited and is now marked true.
        if (!(*visited_global_ptr)[0].exchange(true, std::memory_order_relaxed)) {
            current_level_nodes.push_back(0);
        }
    }

    // Determine the number of threads to use.
    // Use hardware_concurrency, but cap at 16 as specified in the problem.
    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) { // Fallback for systems that report 0 (e.g., VMs without proper info)
        num_threads = 1;
    }
    num_threads = std::min(num_threads, (unsigned int)16);

    // Threshold for parallel processing. Levels with fewer nodes will be processed sequentially
    // to avoid thread overhead.
    // Increased threshold to reduce overhead on smaller levels, especially for graphs like line/tree.
    // A value of num_threads * 16 is chosen to avoid parallelizing very small workloads.
    const size_t PARALLEL_THRESHOLD = num_threads * 16; 

    // Pre-allocate thread-local vectors for results once to reduce allocation/deallocation overhead.
    // These will be cleared and reused in each parallel level.
    std::vector<std::vector<int>> thread_results_storage(num_threads);

    // Main BFS loop: processes level by level until no more nodes are found.
    while (!current_level_nodes.empty()) {
        std::vector<int> next_level_nodes_aggregated; // Collects all newly found nodes for the next level.
        
        // Decide whether to process this level sequentially or in parallel.
        // Sequential for very small levels or if only one thread is available.
        if (current_level_nodes.size() < PARALLEL_THRESHOLD || num_threads == 1) {
            for (int u : current_level_nodes) {
                for (int v : adj_global[u]) {
                    // Try to mark neighbor 'v' as visited.
                    // If `exchange` returns false, it means 'v' was previously unvisited.
                    if (!(*visited_global_ptr)[v].exchange(true, std::memory_order_relaxed)) {
                        next_level_nodes_aggregated.push_back(v); // Add 'v' to the list for the next level.
                    }
                }
            }
        } else { // Parallel processing for larger levels.
            std::vector<std::thread> workers; // Vector to hold worker threads.
            
            // Clear previous results from thread_results_storage for reuse.
            for (unsigned int i = 0; i < num_threads; ++i) {
                thread_results_storage[i].clear();
            }

            size_t level_size = current_level_nodes.size();
            // Calculate chunk size for load balancing. Ceiling division.
            size_t chunk_size = (level_size + num_threads - 1) / num_threads; 

            // Launch worker threads.
            for (unsigned int i = 0; i < num_threads; ++i) {
                size_t start_idx = i * chunk_size;
                if (start_idx >= level_size) {
                    // If there are fewer nodes than threads, some threads might not have work.
                    break; 
                }
                size_t end_idx = std::min(start_idx + chunk_size, level_size);

                workers.emplace_back([&, i, start_idx, end_idx]() {
                    // Iterate through the assigned chunk of nodes in the current level.
                    for (size_t k = start_idx; k < end_idx; ++k) {
                        int u = current_level_nodes[k]; // Current node being processed.
                        // Iterate through neighbors of 'u'.
                        for (int v : adj_global[u]) {
                            // Try to mark neighbor 'v' as visited.
                            // If `exchange` returns false, it means 'v' was previously unvisited.
                            if (!(*visited_global_ptr)[v].exchange(true, std::memory_order_relaxed)) {
                                thread_results_storage[i].push_back(v); // Add 'v' to this thread's result list.
                            }
                        }
                    }
                });
            }

            // Wait for all worker threads to complete their current level processing.
            for (std::thread& t : workers) {
                t.join();
            }

            // Aggregate results from all threads efficiently.
            // First, calculate total size to pre-reserve memory.
            size_t total_next_level_size = 0;
            for (unsigned int i = 0; i < num_threads; ++i) {
                total_next_level_size += thread_results_storage[i].size();
            }
            next_level_nodes_aggregated.reserve(total_next_level_size);

            // Then, insert (move) the contents.
            for (unsigned int i = 0; i < num_threads; ++i) {
                next_level_nodes_aggregated.insert(next_level_nodes_aggregated.end(),
                                                   std::make_move_iterator(thread_results_storage[i].begin()),
                                                   std::make_move_iterator(thread_results_storage[i].end()));
            }
        }
        
        // Prepare for the next level efficiently using swap.
        // current_level_nodes now becomes the nodes for the next iteration (which were in next_level_nodes_aggregated).
        // next_level_nodes_aggregated becomes empty (or holds the old current_level_nodes, which are discarded).
        current_level_nodes.swap(next_level_nodes_aggregated);
    }

    // OUTPUT
    // Collect all visited nodes by iterating through the global visited array.
    std::vector<int> final_output_nodes;
    final_output_nodes.reserve(N); // Pre-allocate memory, N is max possible visited nodes.
    for (int i = 0; i < N; ++i) {
        if ((*visited_global_ptr)[i].load(std::memory_order_relaxed)) {
            final_output_nodes.push_back(i);
        }
    }

    // Print all visited nodes. The order does not matter as per requirements.
    for (int v : final_output_nodes) {
        std::cout << v << "\n";
    }

    return 0;
}
