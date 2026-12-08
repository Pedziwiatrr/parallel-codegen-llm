#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <cstring>
#include <cstdlib>
#include <string>
#include <algorithm>

static inline void cpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

struct Adj {
    int* p;
    int n;
    int cap;
};

static inline void addEdge(Adj& a, int v) {
    if (a.n == a.cap) {
        int nc = a.cap ? a.cap * 2 : 4;
        a.p = (int*)std::realloc(a.p, sizeof(int) * (size_t)nc);
        a.cap = nc;
    }
    a.p[a.n++] = v;
}

struct Pool {
    int T = 1;
    std::vector<std::thread> th;
    std::atomic<unsigned long long> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    std::atomic<int> sleepers{0};
    std::mutex m;
    std::condition_variable cv;
    unsigned long long counter = 0;

    int mode = 0;
    int N = 0;
    const Adj* adj = nullptr;
    int* dist = nullptr;
    int* q = nullptr;
    std::atomic<int> tail{0};
    std::atomic<int> next{0};
    const int* fr = nullptr;
    int fsize = 0;
    int nd = 0;

    static const int BUF = 1024;
    static const int CHUNK = 128;

    void flush(const int* buf, int cnt) {
        int p = tail.fetch_add(cnt, std::memory_order_relaxed);
        std::memcpy(q + p, buf, sizeof(int) * (size_t)cnt);
    }

    void initRange(int id, int na) {
        int b = (int)((long long)N * id / na);
        int e = (int)((long long)N * (id + 1) / na);
        int* D = dist;
        int* Q = q;
        for (int i = b; i < e; i++) {
            __atomic_store_n(&D[i], 0, __ATOMIC_RELAXED);
            Q[i] = 0;
        }
    }

    void bfs() {
        int buf[BUF];
        int cnt = 0;
        const int ndv = nd;
        const int fs = fsize;
        const int* F = fr;
        const Adj* A = adj;
        int* D = dist;
        while (true) {
            int s = next.fetch_add(CHUNK, std::memory_order_relaxed);
            if (s >= fs) break;
            int e = std::min(s + CHUNK, fs);
            for (int i = s; i < e; i++) {
                int u = F[i];
                const int* nbs = A[u].p;
                int dn = A[u].n;
                for (int k = 0; k < dn; k++) {
                    int nb = nbs[k];
                    if (__atomic_load_n(&D[nb], __ATOMIC_RELAXED) == 0) {
                        int expected = 0;
                        if (__atomic_compare_exchange_n(&D[nb], &expected, ndv, false,
                                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                            buf[cnt++] = nb;
                            if (cnt == BUF) { flush(buf, cnt); cnt = 0; }
                        }
                    }
                }
            }
        }
        if (cnt) flush(buf, cnt);
    }

    void run(int id, int na) {
        if (mode == 0) initRange(id, na);
        else bfs();
    }

    void worker(int id) {
        unsigned long long seen = 0;
        while (true) {
            unsigned long long w;
            int spins = 0;
            while (true) {
                w = gen.load(std::memory_order_seq_cst);
                if (w != seen) break;
                if (stop.load(std::memory_order_acquire)) return;
                if (spins < (1 << 14)) {
                    cpuRelax();
                    spins++;
                } else {
                    std::unique_lock<std::mutex> lk(m);
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    cv.wait(lk, [&] {
                        return gen.load(std::memory_order_seq_cst) != seen ||
                               stop.load(std::memory_order_seq_cst);
                    });
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    spins = 0;
                }
            }
            seen = w;
            int na = (int)(w & 0xff);
            if (id < na) {
                run(id, na);
                done.fetch_add(1, std::memory_order_release);
            }
        }
    }

    void start(int t) {
        T = t;
        for (int i = 1; i < T; i++) th.emplace_back(&Pool::worker, this, i);
    }

    void dispatch(int na) {
        if (na <= 1) { run(0, 1); return; }
        done.store(0, std::memory_order_relaxed);
        counter++;
        unsigned long long w = (counter << 8) | (unsigned long long)na;
        gen.store(w, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(m);
            cv.notify_all();
        }
        run(0, na);
        while (done.load(std::memory_order_acquire) < na - 1) cpuRelax();
    }

    void shutdown() {
        stop.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(m);
            cv.notify_all();
        }
        for (auto& t : th) t.join();
        th.clear();
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int N, M;
    std::cin >> N >> M;
    int NN = N > 0 ? N : 1;
    Adj* adj = (Adj*)std::calloc((size_t)NN, sizeof(Adj));

    int hw = (int)std::thread::hardware_concurrency();
    if (hw <= 0) hw = 1;
    if (hw > 16) hw = 16;

    int* dist = (int*)std::calloc((size_t)NN, sizeof(int));
    int* q = (int*)std::malloc(sizeof(int) * (size_t)NN);

    std::unique_ptr<Pool> pool(new Pool());
    pool->adj = adj;
    pool->dist = dist;
    pool->q = q;
    pool->N = N > 0 ? N : 0;

    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        addEdge(adj[u], v);
        addEdge(adj[v], u);
    }
    pool->start(hw);

    pool->mode = 0;
    pool->dispatch(N >= 65536 ? hw : 1);

    int head = 0, tail = 0;
    if (N > 0) {
        q[0] = 0;
        __atomic_store_n(&dist[0], 1, __ATOMIC_RELAXED);
        tail = 1;
    }
    int d = 0;
    pool->mode = 1;
    while (head < tail) {
        int fsize = tail - head;
        int na = (fsize < 1024) ? 1 : std::min(hw, fsize / 256);
        if (na < 2) {
            int nt = tail;
            int nd = d + 2;
            for (int i = head; i < tail; i++) {
                int u = q[i];
                const int* nbs = adj[u].p;
                int dn = adj[u].n;
                for (int k = 0; k < dn; k++) {
                    int nb = nbs[k];
                    if (__atomic_load_n(&dist[nb], __ATOMIC_RELAXED) == 0) {
                        __atomic_store_n(&dist[nb], nd, __ATOMIC_RELAXED);
                        q[nt++] = nb;
                    }
                }
            }
            head = tail;
            tail = nt;
        } else {
            pool->tail.store(tail, std::memory_order_relaxed);
            pool->next.store(0, std::memory_order_relaxed);
            pool->fr = q + head;
            pool->fsize = fsize;
            pool->nd = d + 2;
            pool->dispatch(na);
            head = tail;
            tail = pool->tail.load(std::memory_order_relaxed);
        }
        d++;
    }
    pool->shutdown();
    int total = tail;

    // OUTPUT
    std::string out;
    out.reserve((size_t)total * 14 + 16);
    char tmp[16];
    for (int i = 0; i < total; i++) {
        int v = q[i];
        int dv = dist[v] - 1;
        int len = 0;
        if (v == 0) tmp[len++] = '0';
        while (v > 0) { tmp[len++] = (char)('0' + v % 10); v /= 10; }
        while (len > 0) out.push_back(tmp[--len]);
        out.push_back(' ');
        if (dv == 0) tmp[len++] = '0';
        while (dv > 0) { tmp[len++] = (char)('0' + dv % 10); dv /= 10; }
        while (len > 0) out.push_back(tmp[--len]);
        out.push_back('\n');
    }
    std::cout.write(out.data(), (std::streamsize)out.size());
    std::cout.flush();
    return 0;
}
