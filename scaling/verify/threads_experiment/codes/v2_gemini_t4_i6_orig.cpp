#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm> // For std::min
#include <iterator>  // For std::make_move_iterator

// Constants
const unsigned int GLOBAL_NUM_THREADS = 16;

// Global data structures for easy access by threads.
std::vector<std::vector<int>> adj;
std::atomic<bool>* visited; // Dynamically allocated array of std::atomic<bool>
int N_nodes;               // Stores the total number of nodes for global access

int main() {
    // Optimize C++ standard streams for faster input/output
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int N_in, M; // Use N_in to read N, then assign to global N_nodes
    std::cin >> N_in >> M;
    N_nodes = N_in;

    adj.resize(N_nodes);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    // Dynamically allocate the array of std::atomic<bool>
    visited = new std::atomic<bool>[N_nodes];
    // Initialize all vertices as not visited.
    for (int i = 0; i < N_nodes; ++i) {
        visited[i].store(false, std::memory_order_relaxed);
    }

    std::vector<int> current_level; // Stores nodes to be processed in the current BFS level

    // Start BFS from vertex 0
    // Mark vertex 0 as visited.
    visited[0].store(true, std::memory_order_relaxed);
    current_level.push_back(0);

    // Heuristic threshold: if the current level has fewer nodes than this,
    // process it sequentially to avoid thread creation/joining overhead.
    // Increased from GLOBAL_NUM_THREADS * 2 to GLOBAL_NUM_THREADS * 16 (32 -> 256)
    // to reduce overhead for small levels in sparse graphs.
    const size_t SEQUENTIAL_THRESHOLD = GLOBAL_NUM_THREADS * 16; 

    // Main BFS loop: processes the graph level by level
    while (!current_level.empty()) {
        std::vector<int> next_level_nodes_collector; // Collects all newly discovered nodes for the next level
        
        size_t nodes_to_process = current_level.size();

        if (nodes_to_process < SEQUENTIAL_THRESHOLD) {
            // Process the current level sequentially if it's small.
            for (int curr : current_level) {
                for (int nb : adj[curr]) {
                    bool expected = false;
                    // Atomically check if neighbor is unvisited and mark it as visited.
                    // Using std::memory_order_acq_rel for success and std::memory_order_acquire for failure
                    // to potentially improve performance over default std::memory_order_seq_cst,
                    // while maintaining correctness.
                    if (visited[nb].compare_exchange_strong(expected, true, std::memory_order_acq_rel, std::memory_order_acquire)) {
                        next_level_nodes_collector.push_back(nb);
                    }
                }
            }
        } else {
            // Parallel processing for larger levels.
            std::vector<std::thread> workers; // Vector to hold our worker threads
            // Each thread will write its discovered nodes into its own element
            // in this vector of vectors, avoiding a global mutex during discovery.
            std::vector<std::vector<int>> thread_local_next_level_results(GLOBAL_NUM_THREADS);
            
            // Calculate chunk size for distributing current_level nodes among threads.
            size_t chunk_size = (nodes_to_process + GLOBAL_NUM_THREADS - 1) / GLOBAL_NUM_THREADS;

            // Launch worker threads
            for (unsigned int i = 0; i < GLOBAL_NUM_THREADS; ++i) {
                size_t start_idx = i * chunk_size;
                // If start_idx is beyond the number of nodes, no more work for this thread.
                if (start_idx >= nodes_to_process) {
                    break;
                }
                size_t end_idx = std::min(start_idx + chunk_size, nodes_to_process);
                
                // Emplace a new thread. Using a lambda allows capturing variables by reference.
                workers.emplace_back([&](size_t s_idx, size_t e_idx, unsigned int thread_id){
                    // Pre-reserve capacity for the thread's local result vector to reduce reallocations.
                    // A heuristic: each node in the segment might add 1-2 neighbors to the next level.
                    thread_local_next_level_results[thread_id].reserve((e_idx - s_idx) * 2); 
                    for (size_t k = s_idx; k < e_idx; ++k) {
                        int curr = current_level[k];
                        for (int nb : adj[curr]) {
                            bool expected = false;
                            // Same memory order for parallel part.
                            if (visited[nb].compare_exchange_strong(expected, true, std::memory_order_acq_rel, std::memory_order_acquire)) {
                                thread_local_next_level_results[thread_id].push_back(nb);
                            }
                        }
                    }
                }, start_idx, end_idx, i); // Arguments passed to the lambda
            }

            // Wait for all worker threads to complete their processing for the current level.
            for (std::thread& worker : workers) {
                worker.join();
            }

            // Merge all thread-local results into the main `next_level_nodes_collector`.
            // First, calculate the total size needed for `next_level_nodes_collector` to reserve memory once.
            size_t total_next_level_size = 0;
            for (const auto& local_vec : thread_local_next_level_results) {
                total_next_level_size += local_vec.size();
            }
            next_level_nodes_collector.reserve(total_next_level_size);

            // Use std::make_move_iterator for efficient merging, avoiding element copies.
            for (auto& local_vec : thread_local_next_level_results) {
                next_level_nodes_collector.insert(next_level_nodes_collector.end(),
                                                  std::make_move_iterator(local_vec.begin()),
                                                  std::make_move_iterator(local_vec.end()));
            }
        }

        // The collected nodes for the next level become the current level for the next iteration.
        current_level = std::move(next_level_nodes_collector);
    }

    // OUTPUT
    // After the BFS traversal is complete, iterate through the visited array
    // and print all vertices that were reached. Order does not matter, as per requirements.
    for (int i = 0; i < N_nodes; ++i) {
        if (visited[i].load(std::memory_order_relaxed)) { // Use relaxed load for final check
            std::cout << i << "\n";
        }
    }

    // Deallocate the dynamically allocated visited array to prevent memory leak.
    delete[] visited;

    return 0;
}
