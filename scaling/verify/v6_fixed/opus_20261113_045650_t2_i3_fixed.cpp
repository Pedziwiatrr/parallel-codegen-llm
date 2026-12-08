#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <cstring>
#include <cstddef>
#include <mutex>
#include <condition_variable>

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static const std::vector<std::vector<int>>* g_adj = nullptr;
static std::atomic<int>* g_dist = nullptr;
static int* g_queue = nullptr;
static int g_N = 0;
static int g_T = 1;

static std::atomic<long long> g_tail(0);
static std::atomic<long long> g_next(0);
static std::atomic<unsigned> g_gen(0);
static std::atomic<int> g_done(0);
static std::atomic<bool> g_stop(false);

static std::mutex g_go_mtx;
static std::condition_variable g_go_cv;
static bool g_go = false;
static int g_ready = 0;

static long long g_fe = 0;
static int g_newd = 0;

static const int BUF = 512;
static const long long CHUNK = 128;

static void flush_buf(int* buf, int cnt) {
    if (cnt == 0) return;
    long long pos = g_tail.fetch_add(cnt, std::memory_order_relaxed);
    std::memcpy(g_queue + pos, buf, sizeof(int) * (size_t)cnt);
}

static void process_level() {
    long long fe = g_fe;
    int newd = g_newd;
    int buf[BUF];
    int cnt = 0;
    const std::vector<std::vector<int>>& adj = *g_adj;
    std::atomic<int>* dist = g_dist;
    while (true) {
        long long lo = g_next.fetch_add(CHUNK, std::memory_order_relaxed);
        if (lo >= fe) break;
        long long hi = std::min(fe, lo + CHUNK);
        for (long long i = lo; i < hi; ++i) {
            int u = g_queue[i];
            for (int nb : adj[u]) {
                if (dist[nb].load(std::memory_order_relaxed) == -1) {
                    int expd = -1;
                    if (dist[nb].compare_exchange_strong(expd, newd, std::memory_order_relaxed)) {
                        buf[cnt++] = nb;
                        if (cnt == BUF) {
                            flush_buf(buf, cnt);
                            cnt = 0;
                        }
                    }
                }
            }
        }
    }
    flush_buf(buf, cnt);
}

static void worker() {
    {
        std::unique_lock<std::mutex> lk(g_go_mtx);
        ++g_ready;
        g_go_cv.notify_all();
        g_go_cv.wait(lk, [] { return g_go; });
    }
    unsigned seen = 0;
    while (true) {
        unsigned g;
        int spins = 0;
        while ((g = g_gen.load(std::memory_order_acquire)) == seen) {
            if (++spins > 2000) {
                std::this_thread::yield();
                spins = 0;
            } else {
                cpu_relax();
            }
        }
        seen = g;
        if (g_stop.load(std::memory_order_acquire)) return;
        process_level();
        g_done.fetch_add(1, std::memory_order_release);
    }
}

static void init_arrays() {
    int n = g_N > 0 ? g_N : 1;
    std::atomic<int>* d = new std::atomic<int>[n];
    for (int i = 0; i < n; ++i) d[i].store(-1, std::memory_order_relaxed);
    int* q = new int[n];
    std::memset(q, 0, sizeof(int) * (size_t)n);
    g_dist = d;
    g_queue = q;
}

static void spawner() {
    init_arrays();
    std::vector<std::thread> kids;
    kids.reserve(g_T > 2 ? g_T - 2 : 0);
    for (int i = 2; i < g_T; ++i) kids.emplace_back(worker);
    worker();
    for (auto& th : kids) th.join();
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int N, M;
    std::cin >> N >> M;
    std::vector<std::vector<int>> adj(N);

    unsigned hc = std::thread::hardware_concurrency();
    int T = (int)(hc == 0 ? 1 : hc);
    if (T > 16) T = 16;
    if (T < 1) T = 1;
    g_N = N;
    g_T = T;

    std::thread sp;

    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    if (T > 1) sp = std::thread(spawner);

    g_adj = &adj;
    if (T > 1) {
        std::unique_lock<std::mutex> lk(g_go_mtx);
        g_go_cv.wait(lk, [T] { return g_ready == T - 1; });
        g_go = true;
        lk.unlock();
        g_go_cv.notify_all();
    } else {
        init_arrays();
    }

    std::atomic<int>* dist = g_dist;
    int* queue = g_queue;

    long long head = 0, tail = 0;
    if (N > 0) {
        dist[0].store(0, std::memory_order_relaxed);
        queue[0] = 0;
        tail = 1;
    }
    int level = 0;
    const long long SEQ_THRESHOLD = 2000;

    while (head < tail) {
        long long f = tail - head;
        int newd = level + 1;
        if (T == 1 || f < SEQ_THRESHOLD) {
            long long t = tail;
            for (long long i = head; i < tail; ++i) {
                int u = queue[i];
                for (int nb : adj[u]) {
                    if (dist[nb].load(std::memory_order_relaxed) == -1) {
                        dist[nb].store(newd, std::memory_order_relaxed);
                        queue[t++] = nb;
                    }
                }
            }
            head = tail;
            tail = t;
        } else {
            g_fe = tail;
            g_newd = newd;
            g_next.store(head, std::memory_order_relaxed);
            g_tail.store(tail, std::memory_order_relaxed);
            g_done.store(0, std::memory_order_relaxed);
            g_gen.fetch_add(1, std::memory_order_release);
            process_level();
            int spins = 0;
            while (g_done.load(std::memory_order_acquire) != T - 1) {
                if (++spins > 4000) {
                    std::this_thread::yield();
                    spins = 0;
                } else {
                    cpu_relax();
                }
            }
            long long nt = g_tail.load(std::memory_order_relaxed);
            head = tail;
            tail = nt;
        }
        ++level;
    }

    g_stop.store(true, std::memory_order_release);
    g_gen.fetch_add(1, std::memory_order_release);
    if (sp.joinable()) sp.join();
    long long total = tail;

    // OUTPUT
    for (long long i = 0; i < total; ++i) {
        int v = queue[i];
        std::cout << v << " " << dist[v].load(std::memory_order_relaxed) << "\n";
    }
    return 0;
}
