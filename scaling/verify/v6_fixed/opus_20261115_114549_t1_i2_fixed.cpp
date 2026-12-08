#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <memory>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <condition_variable>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() do {} while (0)
#endif

static const std::vector<std::vector<int>>* g_adj = nullptr;
static std::atomic<int>* g_dist = nullptr;
static int* g_queue = nullptr;
static std::atomic<int> g_tail(0);
static std::atomic<int> g_next(0);
static std::atomic<uint64_t> g_gen(0);   // (sequence << 8) | nactive
static std::atomic<int> g_done(0);
static std::atomic<bool> g_shutdown(false);
static int g_lo = 0, g_hi = 0, g_level = 0;
static std::mutex g_m;
static std::condition_variable g_cv;

static const int BUF = 256;
static const int CHUNK = 128;

static void process_block() {
    const std::vector<std::vector<int>>& adj = *g_adj;
    std::atomic<int>* dist = g_dist;
    int* q = g_queue;
    const int hi = g_hi;
    const int nl = g_level + 1;
    int buf[BUF];
    int cnt = 0;
    while (true) {
        int b = g_next.fetch_add(CHUNK, std::memory_order_relaxed);
        if (b >= hi) break;
        int e = std::min(hi, b + CHUNK);
        for (int i = b; i < e; i++) {
            int u = q[i];
            const std::vector<int>& nbrs = adj[u];
            for (int nb : nbrs) {
                if (dist[nb].load(std::memory_order_relaxed) == -1) {
                    int exp = -1;
                    if (dist[nb].compare_exchange_strong(exp, nl, std::memory_order_relaxed)) {
                        buf[cnt++] = nb;
                        if (cnt == BUF) {
                            int pos = g_tail.fetch_add(BUF, std::memory_order_relaxed);
                            std::memcpy(q + pos, buf, sizeof(int) * BUF);
                            cnt = 0;
                        }
                    }
                }
            }
        }
    }
    if (cnt > 0) {
        int pos = g_tail.fetch_add(cnt, std::memory_order_relaxed);
        std::memcpy(q + pos, buf, sizeof(int) * cnt);
    }
}

static void worker(int id) {
    uint64_t seen = 0;
    while (true) {
        uint64_t g;
        int spins = 0;
        while ((g = g_gen.load(std::memory_order_acquire)) == seen) {
            if (++spins < 4000) {
                CPU_PAUSE();
            } else {
                std::unique_lock<std::mutex> lk(g_m);
                g_cv.wait(lk, [&] { return g_gen.load(std::memory_order_acquire) != seen; });
                spins = 0;
            }
        }
        seen = g;
        if (g_shutdown.load(std::memory_order_acquire)) return;
        int nact = (int)(g & 0xff);
        if (id < nact) {
            process_block();
            g_done.fetch_add(1, std::memory_order_release);
        }
    }
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int N, M;
    std::cin >> N >> M;
    std::vector<std::vector<int>> adj(N);

    int T = (int)std::thread::hardware_concurrency();
    if (T <= 0) T = 4;
    if (T > 16) T = 16;
    std::vector<std::thread> pool;

    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    for (int i = 1; i < T; i++) pool.emplace_back(worker, i);

    std::unique_ptr<std::atomic<int>[]> dist(new std::atomic<int>[N > 0 ? N : 1]);
    for (int i = 0; i < N; i++) dist[i].store(-1, std::memory_order_relaxed);
    std::vector<int> queue(N > 0 ? N : 1);
    g_adj = &adj;
    g_dist = dist.get();
    g_queue = queue.data();

    uint64_t seq = 0;
    int total = 0;
    if (N > 0) {
        dist[0].store(0, std::memory_order_relaxed);
        queue[0] = 0;
        int lo = 0, hi = 1, level = 0;
        const int PAR_THRESHOLD = 4096;
        while (lo < hi) {
            int F = hi - lo;
            int nact = 1;
            if (F >= PAR_THRESHOLD && T > 1) {
                nact = std::min(T, 1 + F / 1024);
            }
            if (nact <= 1) {
                int tail = hi;
                int nl = level + 1;
                int* q = queue.data();
                std::atomic<int>* d = dist.get();
                for (int i = lo; i < hi; i++) {
                    int u = q[i];
                    for (int nb : adj[u]) {
                        if (d[nb].load(std::memory_order_relaxed) == -1) {
                            d[nb].store(nl, std::memory_order_relaxed);
                            q[tail++] = nb;
                        }
                    }
                }
                lo = hi;
                hi = tail;
            } else {
                g_lo = lo; g_hi = hi; g_level = level;
                g_tail.store(hi, std::memory_order_relaxed);
                g_next.store(lo, std::memory_order_relaxed);
                g_done.store(0, std::memory_order_relaxed);
                seq++;
                {
                    std::lock_guard<std::mutex> lk(g_m);
                    g_gen.store((seq << 8) | (uint64_t)nact, std::memory_order_release);
                }
                g_cv.notify_all();
                process_block();
                int spins = 0;
                while (g_done.load(std::memory_order_acquire) != nact - 1) {
                    if (++spins > 2000) std::this_thread::yield();
                    else CPU_PAUSE();
                }
                int tail = g_tail.load(std::memory_order_relaxed);
                lo = hi;
                hi = tail;
            }
            level++;
        }
        total = hi;
    }

    {
        std::lock_guard<std::mutex> lk(g_m);
        g_shutdown.store(true, std::memory_order_release);
        seq++;
        g_gen.store((seq << 8), std::memory_order_release);
    }
    g_cv.notify_all();
    for (auto& t : pool) t.join();

    // OUTPUT
    for (int i = 0; i < total; i++) {
        int v = queue[i];
        std::cout << v << " " << dist[v].load(std::memory_order_relaxed) << "\n";
    }
    return 0;
}
