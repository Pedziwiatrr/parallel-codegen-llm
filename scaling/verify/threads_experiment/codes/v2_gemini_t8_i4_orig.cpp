#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm> // For std::min, std::max
#include <functional> // For std::cref, std::ref
#include <memory>     // For std::unique_ptr
#include <iterator>   // For std::make_move_iterator

// Global graph and visited array, made accessible to worker threads
std::vector<std::vector<int>> adj;
std::unique_ptr<std::atomic<bool>[]> visited_global;
std::vector<int> final_order; // To store all visited nodes for final output

// A function for worker threads to process a chunk of the current BFS level
void bfs_worker(const std::vector<int>& current_level_nodes_ref, 
                size_t start_idx, size_t end_idx,                  
                std::vector<int>& thread_local_next_level_nodes) { 
    for (size_t i = start_idx; i < end_idx; ++i) {
        int u = current_level_nodes_ref[i]; 
        for (int v : adj[u]) {
            bool expected = false; 
            // Atomically check if v is visited and try to mark it true.
            // If compare_exchange_strong returns true, this thread successfully marked v as visited.
            // Use std::memory_order_relaxed as we only care about the final state of `visited_global[v]`
            // and no other data is dependent on the visibility of this write across threads for this algorithm.
            if (visited_global[v].compare_exchange_strong(expected, true, std::memory_order_relaxed, std::memory_order_relaxed)) {
                thread_local_next_level_nodes.push_back(v); 
            }
        }
    }
}

int main() {
    // Optimize C++ standard streams for faster input/output
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int N_int, M_int; // Use int for N, M as read from cin
    std::cin >> N_int >> M_int;
    size_t N = N_int; // Convert to size_t for vector indexing and sizing
    size_t M = M_int;

    adj.resize(N);
    // Initialize the unique_ptr to a dynamically allocated array of std::atomic<bool>
    visited_global = std::make_unique<std::atomic<bool>[]>(N); // Each atomic<bool> is default-initialized to false.

    // Read graph edges and build adjacency lists
    for (size_t i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    
    // Determine the number of threads to use.
    // The problem specifies 16 hardware threads are available.
    // std::thread::hardware_concurrency() usually reports the number of logical cores.
    // We cap it at 16 as per the problem constraints.
    const unsigned int max_allowed_threads = 16;
    unsigned int num_threads = std::min(max_allowed_threads, std::thread::hardware_concurrency());
    if (num_threads == 0) num_threads = 1; // Ensure at least one thread runs if hardware_concurrency returns 0

    std::vector<int> current_level_nodes; // Nodes to process in the current BFS level
    std::vector<int> next_level_nodes;    // Nodes discovered for the next BFS level

    // Reserve memory to reduce reallocations during BFS, improving performance
    final_order.reserve(N); // final_order will never exceed N elements.
    current_level_nodes.reserve(N); // current_level_nodes can temporarily hold up to N elements (e.g., if graph is a star)
    next_level_nodes.reserve(N);    // next_level_nodes can temporarily hold up to N elements

    // Start BFS from node 0
    // Mark node 0 as visited. No contention at this point, so relaxed memory order is fine.
    if (N > 0) { // Check N > 0 to prevent out-of-bounds access if graph is empty
        visited_global[0].store(true, std::memory_order_relaxed);
        current_level_nodes.push_back(0); // Add starting node to the first level
        final_order.push_back(0);         // Add starting node to the list of all visited nodes
    }

    // Main BFS loop: continues as long as there are nodes in the current level
    while (!current_level_nodes.empty()) {
        next_level_nodes.clear(); // Clear the list for nodes of the upcoming level (capacity preserved from initial reserve(N))
        
        size_t total_nodes_in_level = current_level_nodes.size();

        // Heuristic: If the current level is very small, process it sequentially
        // This avoids the overhead of thread creation/joining for minimal work.
        // Increased threshold from num_threads * 4 to num_threads * 16 for better performance on tree-like graphs
        // by reducing parallelism overhead for small levels.
        const size_t SEQUENTIAL_THRESHOLD = num_threads * 16; 

        if (total_nodes_in_level < SEQUENTIAL_THRESHOLD) {
            // Process sequentially in the main thread
            for (int u : current_level_nodes) {
                for (int v : adj[u]) {
                    bool expected = false;
                    if (visited_global[v].compare_exchange_strong(expected, true, std::memory_order_relaxed, std::memory_order_relaxed)) {
                        next_level_nodes.push_back(v);
                    }
                }
            }
        } else {
            // Parallel processing branch
            // Prepare per-thread local storage for nodes discovered for the next level
            std::vector<std::vector<int>> thread_local_next_levels(num_threads);
            
            // Calculate average degree to estimate potential number of neighbors.
            size_t avg_degree_graph = (N > 0) ? (2ULL * M / N) : 0;
            
            size_t estimated_nodes_per_thread_next_level = 0;
            if (total_nodes_in_level > 0) {
                 // Heuristic estimate: Nodes per thread * average degree.
                 size_t heuristic_estimate = total_nodes_in_level / num_threads * avg_degree_graph;
                 
                 // Upper bound estimate: A fraction of total nodes divided by threads, plus a buffer.
                 // This guards against very high average degrees or misjudgments by heuristic_estimate.
                 size_t upper_bound_estimate = N / num_threads + 64; 

                 // Use the minimum of the heuristic and upper bound, to be conservative.
                 estimated_nodes_per_thread_next_level = std::min(heuristic_estimate, upper_bound_estimate);

                 // Ensure a minimum capacity to avoid too many small reallocations.
                 estimated_nodes_per_thread_next_level = std::max(estimated_nodes_per_thread_next_level, (size_t)32);
            }

            for (auto& vec : thread_local_next_levels) {
                if (estimated_nodes_per_thread_next_level > 0) {
                    vec.reserve(estimated_nodes_per_thread_next_level);
                }
            }

            std::vector<std::thread> workers;
            workers.reserve(num_threads); // Reserve space for thread objects

            // Divide the nodes in the current level among the worker threads
            size_t nodes_per_thread_base = total_nodes_in_level / num_threads;
            size_t remainder = total_nodes_in_level % num_threads;

            size_t start_idx = 0;
            for (unsigned int i = 0; i < num_threads; ++i) {
                size_t end_idx = start_idx + nodes_per_thread_base + (i < remainder ? 1 : 0);
                if (start_idx < end_idx) { // Only create threads for actual work
                    workers.emplace_back(bfs_worker, 
                                         std::cref(current_level_nodes), 
                                         start_idx, end_idx,
                                         std::ref(thread_local_next_levels[i]));
                }
                start_idx = end_idx;
            }

            // Wait for all worker threads to complete their processing for the current level
            for (auto& worker : workers) {
                if (worker.joinable()) {
                    worker.join();
                }
            }

            // Merge all thread-local discovered nodes into the global `next_level_nodes` vector.
            // The initial `next_level_nodes.reserve(N)` call ensures `next_level_nodes` has enough capacity
            // for all merged elements, so no further `reserve` is needed here.
            for (auto& local_nodes : thread_local_next_levels) {
                if (!local_nodes.empty()) {
                    // Use std::make_move_iterator to efficiently move elements and avoid copies
                    next_level_nodes.insert(next_level_nodes.end(), 
                                            std::make_move_iterator(local_nodes.begin()), 
                                            std::make_move_iterator(local_nodes.end()));
                }
            }
        } // End of parallel/sequential processing branch
        
        // Prepare for the next iteration: the nodes just discovered become the current level
        current_level_nodes.swap(next_level_nodes);
        
        // Add all nodes from the (now) current_level_nodes (which were the newly discovered ones)
        // to the final list of visited nodes. Using move iterators for efficiency.
        // `final_order` was reserved for N, so this insert should not reallocate.
        if (!current_level_nodes.empty()) {
            final_order.insert(final_order.end(), 
                               std::make_move_iterator(current_level_nodes.begin()), 
                               std::make_move_iterator(current_level_nodes.end()));
        }
    }

    // OUTPUT
    for (int v : final_order) {
        std::cout << v << "\n";
    }
    return 0;
}
