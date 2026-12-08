#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm> // For std::min
#include <iterator>  // For std::make_move_iterator
#include <memory>    // For std::unique_ptr, std::make_unique

// Adjacency list - made global for easier access within the worker function.
std::vector<std::vector<int>> adj;
// Visited array - uses atomic<bool> for thread-safe marking of visited nodes.
std::unique_ptr<std::atomic<bool>[]> visited;
// Total number of nodes, also global for convenience.
int N_nodes;

// Worker function for parallel BFS. Each thread gets a portion of the current_frontier.
void parallel_bfs_worker(
    const std::vector<int>& current_frontier_ref, // Reference to current frontier (read-only for worker)
    std::vector<int>& next_frontier_local,        // Local vector to collect next frontier nodes (write-only for worker)
    size_t start_idx, size_t end_idx) {            // Indices for the chunk of current_frontier to process

    for (size_t i = start_idx; i < end_idx; ++i) {
        int u = current_frontier_ref[i];
        for (int v : adj[u]) {
            bool expected = false;
            // Atomically mark 'v' as visited.
            // If this thread successfully changes 'visited[v]' from false to true,
            // then 'v' is a newly discovered node. Add it to this thread's local 'next_frontier_local'.
            // acquire-release semantics ensure memory visibility for correctly discovered nodes.
            if (visited[v].compare_exchange_strong(expected, true,
                                                    std::memory_order_acq_rel,
                                                    std::memory_order_relaxed)) {
                next_frontier_local.push_back(v);
            }
        }
    }
}

int main() {
    // Optimize C++ standard streams for faster input/output.
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    int M; // Number of edges
    std::cin >> N_nodes >> M;
    adj.resize(N_nodes);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        // Graph is undirected, add edge for both directions.
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    // Initialize visited array: all nodes are initially unvisited.
    // Use std::make_unique to allocate the array of std::atomic<bool>.
    // Each std::atomic<bool> is default-constructed, which initializes its value to false.
    visited = std::make_unique<std::atomic<bool>[]>(N_nodes);

    // Initial frontier for BFS starts with node 0.
    std::vector<int> current_frontier;
    if (N_nodes > 0) { // Ensure graph is not empty before accessing index 0.
        current_frontier.push_back(0);
        // Mark source node as visited.
        // CHANGED: Using memory_order_release to ensure the initial visited state is flushed
        // and visible to all other threads before they potentially start execution.
        visited[0].store(true, std::memory_order_release);
    }

    // Determine the number of threads to use.
    // The test setup specifies 16 hardware threads. std::thread::hardware_concurrency() should return this.
    unsigned int num_threads_to_use = std::thread::hardware_concurrency();
    if (num_threads_to_use == 0) { // Fallback if hardware_concurrency returns 0 (e.g., unknown or unsupported)
        num_threads_to_use = 1;
    }

    // Define a threshold for switching to sequential processing.
    // CHANGED: Increased the threshold significantly from 1024 to 16384.
    // This helps reduce the overhead of thread creation/joining and frontier merging
    // when the amount of work per level is small, which is often the case for
    // graphs like line.txt and tree.txt. For 16 threads, this means parallel
    // execution will only be chosen if each thread can process at least ~1024
    // nodes from the current frontier, making the parallelism overhead more worthwhile.
    const size_t SEQUENTIAL_THRESHOLD = 16384; 

    // Main BFS loop: continues as long as there are nodes in the current frontier.
    while (!current_frontier.empty()) {
        size_t current_frontier_size = current_frontier.size();

        if (current_frontier_size < SEQUENTIAL_THRESHOLD) {
            // Process the current frontier sequentially to avoid parallel overhead
            // when the amount of work per thread is too small.
            std::vector<int> next_frontier_local;
            for (int u : current_frontier) {
                for (int v : adj[u]) {
                    bool expected = false;
                    // Already correct: `acq_rel` on success for `compare_exchange_strong` ensures
                    // visibility of `visited[v]` changes across BFS levels and threads.
                    if (visited[v].compare_exchange_strong(expected, true,
                                                            std::memory_order_acq_rel,
                                                            std::memory_order_relaxed)) {
                        next_frontier_local.push_back(v);
                    }
                }
            }
            current_frontier.swap(next_frontier_local);
        } else {
            // Parallel processing for larger frontiers.
            std::vector<std::vector<int>> next_frontier_parts(num_threads_to_use);
            std::vector<std::thread> threads;

            // Calculate chunk size for each thread.
            // This ensures work is distributed as evenly as possible.
            size_t chunk_size = (current_frontier_size + num_threads_to_use - 1) / num_threads_to_use;

            // Create and launch threads.
            for (unsigned int i = 0; i < num_threads_to_use; ++i) {
                size_t start_idx = i * chunk_size;
                size_t end_idx = std::min(current_frontier_size, start_idx + chunk_size);

                if (start_idx < end_idx) { // Only create a thread if there's actual work for it.
                    threads.emplace_back(parallel_bfs_worker, std::cref(current_frontier),
                                         std::ref(next_frontier_parts[i]),
                                         start_idx, end_idx);
                }
            }

            // Wait for all threads to complete their assigned work for the current level.
            for (auto& t : threads) {
                t.join();
            }

            // Merge all parts collected by threads into a single new_current_frontier.
            std::vector<int> next_frontier_merged;
            // Pre-calculate total size to reserve memory once, minimizing reallocations.
            size_t total_next_frontier_size = 0;
            for (unsigned int i = 0; i < num_threads_to_use; ++i) {
                total_next_frontier_size += next_frontier_parts[i].size();
            }
            next_frontier_merged.reserve(total_next_frontier_size);

            // Concatenate all thread-local frontiers into the merged frontier.
            // std::make_move_iterator is used for potentially more efficient merging by moving elements.
            for (unsigned int i = 0; i < num_threads_to_use; ++i) {
                next_frontier_merged.insert(next_frontier_merged.end(),
                                            std::make_move_iterator(next_frontier_parts[i].begin()),
                                            std::make_move_iterator(next_frontier_parts[i].end()));
            }

            // Replace the current_frontier with the newly built next_frontier_merged.
            // `swap` is an efficient way to do this without copying large vectors.
            current_frontier.swap(next_frontier_merged);
        }
    }

    // OUTPUT
    // Collect all visited nodes after the BFS is complete and print them.
    // Order does not matter, so iterating through the visited array is suitable.
    for (int i = 0; i < N_nodes; ++i) {
        // Relaxed memory order is sufficient here as all concurrent operations have completed
        // and threads have joined. We are simply reading the final state.
        if (visited[i].load(std::memory_order_relaxed)) {
            std::cout << i << "\n";
        }
    }

    return 0;
}
