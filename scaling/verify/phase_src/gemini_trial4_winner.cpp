#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm> // For std::min
#include <chrono>  // BENCH
#include <cstdio>  // BENCH

int main() {
    auto ph_t0 = std::chrono::steady_clock::now(); // BENCH
    // Optimize C++ standard streams for faster input/output.
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int N, M;
    std::cin >> N >> M;

    // Adjacency list for the graph.
    // Vertices are 0-indexed.
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u); // Graph is undirected
    }
    auto ph_t1 = std::chrono::steady_clock::now(); // BENCH

    if (N == 0) {
        return 0; // Empty graph, nothing to do.
    }

    // `visited` array using std::atomic<bool> for thread-safe marking of visited vertices.
    std::vector<std::atomic<bool>> visited(N);
    for (int i = 0; i < N; ++i) {
        visited[i].store(false, std::memory_order_relaxed); // Initialize all to false
    }

    // `current_level_nodes` stores vertices to be processed in the current BFS level.
    std::vector<int> current_level_nodes;
    // `overall_visited_for_output` collects all unique visited nodes for final output.
    std::vector<int> overall_visited_for_output;
    overall_visited_for_output.reserve(N); // Pre-allocate memory to reduce reallocations

    // Start BFS from vertex 0.
    // Atomically mark vertex 0 as visited and add it to the first level and output list.
    visited[0].store(true, std::memory_order_relaxed);
    current_level_nodes.push_back(0);
    overall_visited_for_output.push_back(0);

    // Determine the number of threads to use.
    int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) { // Fallback if hardware_concurrency() returns 0 (unlikely)
        num_threads = 2;
    }
    // A heuristic threshold to decide when to parallelize a BFS level.
    // If the number of nodes in the current level is below this, process sequentially.
    // This avoids high thread creation/joining overhead for small levels (e.g., in line graphs).
    const int PARALLEL_THRESHOLD = 256; 

    // Main BFS loop: processes level by level.
    while (!current_level_nodes.empty()) {
        std::vector<int> next_level_nodes_local;
        int nodes_in_current_level = current_level_nodes.size();

        // Decide whether to run this level sequentially or in parallel.
        // Sequential if the current level is small or if there are fewer nodes than threads (meaning not enough work per thread).
        bool should_run_sequentially = (nodes_in_current_level < PARALLEL_THRESHOLD) || 
                                       (nodes_in_current_level < num_threads);

        if (should_run_sequentially) {
            // Process sequentially in the main thread
            for (int curr : current_level_nodes) {
                for (int nb : adj[curr]) {
                    bool was_false = false;
                    // Atomically try to mark the neighbor as visited.
                    if (visited[nb].compare_exchange_strong(was_false, true)) {
                        next_level_nodes_local.push_back(nb);
                        overall_visited_for_output.push_back(nb); // Add to the final output list
                    }
                }
            }
        } else {
            // Parallel processing path
            std::vector<std::thread> threads;
            // Each thread will accumulate newly discovered nodes in its own vector.
            // Vector is sized by `num_threads` as threads are indexed by `i` from 0 to `effective_num_threads_for_this_level - 1`.
            std::vector<std::vector<int>> thread_accumulated_next_level_nodes(num_threads);

            // Determine the actual number of threads to launch for this level, capped by available work.
            int effective_num_threads_for_this_level = std::min(num_threads, nodes_in_current_level);

            // Calculate chunk size for work distribution, using ceiling division.
            int chunk_size = (nodes_in_current_level + effective_num_threads_for_this_level - 1) / effective_num_threads_for_this_level;

            // Launch threads to process the current level's nodes in parallel chunks.
            for (int i = 0; i < effective_num_threads_for_this_level; ++i) {
                int start_idx = i * chunk_size;
                int end_idx = std::min(nodes_in_current_level, start_idx + chunk_size);
                
                // Create a thread that processes a specific chunk of nodes.
                // Capture shared data by reference ([&]) and loop-specific variables by value.
                threads.emplace_back([&, start_idx, end_idx, i]() {
                    for (int k = start_idx; k < end_idx; ++k) {
                        int curr = current_level_nodes[k];
                        // Iterate over neighbors of the current node.
                        for (int nb : adj[curr]) {
                            bool was_false = false;
                            // Atomically try to mark the neighbor as visited.
                            // compare_exchange_strong returns true if `visited[nb]` was `false` and is now `true`.
                            if (visited[nb].compare_exchange_strong(was_false, true)) {
                                // If successfully marked, add to this thread's local list for the next level.
                                thread_accumulated_next_level_nodes[i].push_back(nb);
                            }
                        }
                    }
                });
            }

            // Wait for all launched threads to complete their work for the current level.
            for (auto& t : threads) {
                t.join();
            }
            
            // Merge all thread-local results into a single vector for the next level.
            // This merging happens sequentially in the main thread after all workers have finished,
            // ensuring thread-safety for `next_level_nodes_local` and `overall_visited_for_output`.
            for (int i = 0; i < effective_num_threads_for_this_level; ++i) {
                // Optimize merging by reserving space to avoid multiple reallocations.
                next_level_nodes_local.reserve(next_level_nodes_local.size() + thread_accumulated_next_level_nodes[i].size());
                overall_visited_for_output.reserve(overall_visited_for_output.size() + thread_accumulated_next_level_nodes[i].size());
                
                for (int node : thread_accumulated_next_level_nodes[i]) {
                    next_level_nodes_local.push_back(node);
                    overall_visited_for_output.push_back(node); // Add to the final output list
                }
            }
        }
        
        // Prepare for the next iteration: the newly discovered nodes become the current level.
        current_level_nodes = std::move(next_level_nodes_local);
    }

    // Print all visited nodes, one per line. Order does not matter for correctness.
    auto ph_t2 = std::chrono::steady_clock::now(); // BENCH
    for (int node : overall_visited_for_output) {
        std::cout << node << "\n";
    }

    std::cout.flush(); // BENCH
    auto ph_t3 = std::chrono::steady_clock::now(); // BENCH
    std::fprintf(stderr, "PHASE_PARSE_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t1 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_TOTAL_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t0).count()); // BENCH
    std::fprintf(stderr, "PHASE_BFS_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t2 - ph_t1).count()); // BENCH
    std::fprintf(stderr, "PHASE_PRINT_MS %.3f\n", std::chrono::duration<double, std::milli>(ph_t3 - ph_t2).count()); // BENCH
    return 0;
}
