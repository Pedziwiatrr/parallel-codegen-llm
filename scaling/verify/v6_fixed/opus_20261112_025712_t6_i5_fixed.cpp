#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <memory>
#include <string>
#include <algorithm>
#include <mutex>
#include <condition_variable>
#include <cstdlib>
#include <cstddef>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() do {} while (0)
#endif

struct AdjList {
    int* p;
    int n;
    int cap;
};

static inline void addEdge(AdjList& a, int v) {
    if (a.n == a.cap) {
        int nc = a.cap ? a.cap * 2 : 4;
        a.p = (int*)std::realloc(a.p, (size_t)nc * sizeof(int));
        a.cap = nc;
    }
    a.p[a.n++] = v;
}

static inline int ldD(int* d, int i) { return __atomic_load_n(d + i, __ATOMIC_RELAXED); }
static inline void stD(int* d, int i, int v) { __atomic_store_n(d + i, v, __ATOMIC_RELAXED); }
static inline bool casD(int* d, int i, int v) {
    int exp = 0;
    return __atomic_compare_exchange_n(d + i, &exp, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
}

struct BfsPool {
    std::vector<std::thread> threads;
    std::atomic<unsigned> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    std::atomic<int> next{0};
    std::mutex mtx;
    std::condition_variable cv;
    unsigned counter = 0;
    int P = 1;

    const AdjList* adj = nullptr;
    int* dist = nullptr;
    int* q = nullptr;
    std::atomic<int>* tail = nullptr;
    int lo = 0, hi = 0, level = 0, ch = 512;

    void work() {
        const int BUF = 1024;
        int buf[BUF];
        int cnt = 0;
        int nd = level + 2; // stored as distance+1
        int H = hi;
        int CH = ch;
        int* D = dist;
        int* Q = q;
        const AdjList* A = adj;
        while (true) {
            int b = next.fetch_add(CH, std::memory_order_relaxed);
            if (b >= H) break;
            int e = b + CH;
            if (e > H) e = H;
            for (int i = b; i < e; i++) {
                int u = Q[i];
                const AdjList& L = A[u];
                const int* pp = L.p;
                int n = L.n;
                for (int j = 0; j < n; j++) {
                    int nb = pp[j];
                    if (ldD(D, nb) == 0) {
                        if (casD(D, nb, nd)) {
                            buf[cnt++] = nb;
                            if (cnt == BUF) {
                                int pos = tail->fetch_add(cnt, std::memory_order_relaxed);
                                std::copy(buf, buf + cnt, Q + pos);
                                cnt = 0;
                            }
                        }
                    }
                }
            }
        }
        if (cnt) {
            int pos = tail->fetch_add(cnt, std::memory_order_relaxed);
            std::copy(buf, buf + cnt, Q + pos);
        }
    }

    void worker(int id) {
        unsigned seen = 0;
        while (true) {
            unsigned g = 0;
            int spins = 0;
            bool got = false;
            while (spins < 40000) {
                g = gen.load(std::memory_order_acquire);
                if (g != seen) { got = true; break; }
                if (stop.load(std::memory_order_acquire)) return;
                CPU_PAUSE();
                spins++;
            }
            if (!got) {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] {
                    return gen.load(std::memory_order_acquire) != seen ||
                           stop.load(std::memory_order_acquire);
                });
                g = gen.load(std::memory_order_acquire);
                if (g == seen) return;
            }
            seen = g;
            int nt = (int)(g & 0xffu);
            if (id < nt) {
                work();
                done.fetch_add(1, std::memory_order_release);
            }
        }
    }

    void start() {
        for (int i = 1; i < P; i++) threads.emplace_back(&BfsPool::worker, this, i);
    }

    void runLevel(int nt) {
        done.store(0, std::memory_order_relaxed);
        next.store(lo, std::memory_order_relaxed);
        counter++;
        unsigned g = (counter << 8) | (unsigned)nt;
        {
            std::lock_guard<std::mutex> lk(mtx);
            gen.store(g, std::memory_order_release);
        }
        cv.notify_all();
        work();
        while (done.load(std::memory_order_acquire) != nt - 1) CPU_PAUSE();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop.store(true, std::memory_order_release);
        }
        cv.notify_all();
        for (auto& t : threads) t.join();
        threads.clear();
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int N, M;
    std::cin >> N >> M;
    AdjList* adj = (AdjList*)std::calloc((size_t)(N > 0 ? N : 1), sizeof(AdjList));

    unsigned hc = std::thread::hardware_concurrency();
    int P = (int)(hc == 0 ? 1 : hc);
    if (P > 16) P = 16;
    if (P < 1) P = 1;

    int* dist = (int*)std::calloc((size_t)(N > 0 ? N : 1), sizeof(int));
    int* q = (int*)std::malloc((size_t)(N > 0 ? N : 1) * sizeof(int));
    std::atomic<int> tail{0};

    BfsPool pool;
    pool.P = P;
    pool.adj = adj;
    pool.dist = dist;
    pool.q = q;
    pool.tail = &tail;

    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        addEdge(adj[u], v);
        addEdge(adj[v], u);
    }
    pool.start();

    int total = 0;
    if (N > 0) {
        stD(dist, 0, 1);
        q[0] = 0;
        int lo = 0, hi = 1, level = 0;
        while (lo < hi) {
            int fsz = hi - lo;
            int nt = 1;
            if (P > 1 && fsz >= 1024) {
                nt = fsz / 128;
                if (nt > P) nt = P;
                if (nt < 1) nt = 1;
            }
            if (nt == 1) {
                int t = hi;
                int nd = level + 2;
                for (int i = lo; i < hi; i++) {
                    int u = q[i];
                    const AdjList& L = adj[u];
                    const int* pp = L.p;
                    int n = L.n;
                    for (int j = 0; j < n; j++) {
                        int nb = pp[j];
                        if (ldD(dist, nb) == 0) {
                            stD(dist, nb, nd);
                            q[t++] = nb;
                        }
                    }
                }
                tail.store(t, std::memory_order_relaxed);
            } else {
                tail.store(hi, std::memory_order_relaxed);
                pool.lo = lo;
                pool.hi = hi;
                pool.level = level;
                int c = fsz / (nt * 16);
                if (c < 32) c = 32;
                if (c > 1024) c = 1024;
                pool.ch = c;
                pool.runLevel(nt);
            }
            lo = hi;
            hi = tail.load(std::memory_order_relaxed);
            level++;
        }
        total = hi;
    }
    pool.shutdown();

    // OUTPUT
    std::string out;
    out.reserve((size_t)total * 16 + 16);
    char tmp[16];
    for (int i = 0; i < total; i++) {
        int v = q[i];
        int d = ldD(dist, v) - 1;
        int n = 0;
        int x = v;
        do { tmp[n++] = char('0' + x % 10); x /= 10; } while (x);
        while (n) out.push_back(tmp[--n]);
        out.push_back(' ');
        x = d;
        do { tmp[n++] = char('0' + x % 10); x /= 10; } while (x);
        while (n) out.push_back(tmp[--n]);
        out.push_back('\n');
    }
    std::cout.write(out.data(), (std::streamsize)out.size());
    std::cout.flush();
    return 0;
}
