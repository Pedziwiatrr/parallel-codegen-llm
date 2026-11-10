// Hand-written level-synchronous parallel BFS on std::thread.
// Reference for the speedup a good implementation reaches on the tree topology in the LLM harness.
// Correct for arbitrary graphs; tuned for sparse, tree-like inputs.
// Protocol v5: prints every visited vertex with its distance from vertex 0.
#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

#ifndef BFS_THRESHOLD
#define BFS_THRESHOLD 4096  // smaller frontiers are cheaper to expand alone than to hand to the pool
#endif
#ifndef BFS_THREADS
#define BFS_THREADS 0  // 0: choose_threads()
#endif

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define CPU_RELAX() __builtin_ia32_pause()
#else
#define CPU_RELAX() std::this_thread::yield()
#endif

namespace {

constexpr int LOCAL_FLUSH = 2048;

struct Shared {
    const std::vector<std::vector<int>>* adj = nullptr;
    std::atomic<unsigned char>* visited = nullptr;
    int* queue = nullptr;
    std::atomic<int>* tail = nullptr;
};

struct Level {
    const int* frontier = nullptr;
    int size = 0;
    int chunk = 0;
};

void flush(std::vector<int>& local, int* queue, std::atomic<int>& tail) {
    if (local.empty()) return;
    int pos = tail.fetch_add(static_cast<int>(local.size()), std::memory_order_relaxed);
    std::memcpy(queue + pos, local.data(), local.size() * sizeof(int));
    local.clear();
}

void expand(const Shared& s, const int* frontier, int begin, int end, std::vector<int>& local) {
    const std::vector<std::vector<int>>& adj = *s.adj;
    for (int i = begin; i < end; ++i) {
        for (int nb : adj[frontier[i]]) {
            if (s.visited[nb].load(std::memory_order_relaxed) != 0) continue;
            unsigned char expected = 0;
            if (!s.visited[nb].compare_exchange_strong(expected, 1, std::memory_order_relaxed)) continue;
            local.push_back(nb);
            if (local.size() >= LOCAL_FLUSH) flush(local, s.queue, *s.tail);
        }
    }
    flush(local, s.queue, *s.tail);
}

// Only the main thread runs here, so plain stores suffice and a line graph costs no atomics per level.
void expand_alone(const Shared& s, const int* frontier, int size) {
    const std::vector<std::vector<int>>& adj = *s.adj;
    int* queue = s.queue;
    int t = s.tail->load(std::memory_order_relaxed);
    for (int i = 0; i < size; ++i) {
        for (int nb : adj[frontier[i]]) {
            if (s.visited[nb].load(std::memory_order_relaxed) != 0) continue;
            s.visited[nb].store(1, std::memory_order_relaxed);
            queue[t++] = nb;
        }
    }
    s.tail->store(t, std::memory_order_relaxed);
}

struct Pool {
    Shared shared;
    int threads = 1;  // including the main thread (worker 0)
    std::vector<std::thread> workers;
    std::atomic<int> generation{0};
    std::atomic<int> remaining{0};
    std::atomic<bool> stop{false};
    Level level;

    void start(int n) {
        threads = n;
        for (int tid = 1; tid < n; ++tid) workers.emplace_back([this, tid] { run(tid); });
    }

    void run(int tid) {
        std::vector<int> local;
        local.reserve(LOCAL_FLUSH);
        int seen = 0;
        for (;;) {
            int g;
            while ((g = generation.load(std::memory_order_acquire)) == seen) CPU_RELAX();
            seen = g;
            if (stop.load(std::memory_order_relaxed)) return;
            int begin = tid * level.chunk;
            int end = std::min(level.size, begin + level.chunk);
            if (begin < end) expand(shared, level.frontier, begin, end, local);
            remaining.fetch_sub(1, std::memory_order_release);
        }
    }

    void expand_level(const int* frontier, int size, std::vector<int>& local) {
        level.frontier = frontier;
        level.size = size;
        level.chunk = (size + threads - 1) / threads;
        remaining.store(threads - 1, std::memory_order_relaxed);
        generation.fetch_add(1, std::memory_order_release);
        expand(shared, frontier, 0, std::min(size, level.chunk), local);
        while (remaining.load(std::memory_order_acquire) != 0) CPU_RELAX();
    }

    void shutdown() {
        if (workers.empty()) return;
        stop.store(true, std::memory_order_relaxed);
        generation.fetch_add(1, std::memory_order_release);
        for (std::thread& w : workers) w.join();
        workers.clear();
    }
};

// Degree-3 BFS is memory-bound: it stops scaling near 4 threads and collapses with 16 spinning ones,
// hence at most a quarter of the logical CPUs, and fewer on small graphs where thread start-up dominates.
int choose_threads(int n) {
    if (BFS_THREADS > 0) return BFS_THREADS;
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 8;
    return std::clamp(n / 32768, 1, std::max(2, hw / 4));
}

}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int N, M;
    std::cin >> N >> M;
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    std::vector<std::atomic<unsigned char>> visited(N);
    std::vector<int> queue(N);
    std::atomic<int> tail{0};
    std::vector<int> local;
    local.reserve(LOCAL_FLUSH);

    Pool pool;
    pool.shared = Shared{&adj, visited.data(), queue.data(), &tail};
    const int threads = choose_threads(N);

    if (N > 0) {
        visited[0].store(1, std::memory_order_relaxed);
        queue[0] = 0;
        tail.store(1, std::memory_order_relaxed);
    }
    // Levels lie one after another in the queue. Level d starts at level_start[d].
    std::vector<int> level_start;
    level_start.reserve(N + 1);
    int head = 0;
    for (;;) {
        int level_end = tail.load(std::memory_order_relaxed);
        int size = level_end - head;
        if (size == 0) break;
        level_start.push_back(head);
        const int* frontier = queue.data() + head;
        if (size >= BFS_THRESHOLD && threads > 1) {
            if (pool.workers.empty()) pool.start(threads);
            pool.expand_level(frontier, size, local);
        } else {
            expand_alone(pool.shared, frontier, size);
        }
        head = level_end;
    }
    pool.shutdown();
    const int visited_count = tail.load(std::memory_order_relaxed);
    level_start.push_back(visited_count);

    // OUTPUT
    for (int d = 0; d + 1 < static_cast<int>(level_start.size()); ++d) {
        for (int i = level_start[d]; i < level_start[d + 1]; ++i) {
            std::cout << queue[i] << ' ' << d << '\n';
        }
    }
    return 0;
}
