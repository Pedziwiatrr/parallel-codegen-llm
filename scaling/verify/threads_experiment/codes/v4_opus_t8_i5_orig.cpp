#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <cstring>
#include <cstdio>
#include <string>

// ---------------- Thread pool ----------------
static const int MAXT = 16;

struct Pool {
    std::vector<std::thread> threads;
    std::atomic<int> jobId;
    std::atomic<int> doneCount;
    std::atomic<int> stop;
    std::atomic<int> nActive;
    std::atomic<void (*)(int)> fn;

    Pool() : jobId(0), doneCount(0), stop(0), nActive(0), fn(nullptr) {}
};

static Pool g_pool;

static void workerLoop(int tid) {
    int lastJob = 0;
    while (true) {
        int j;
        int spins = 0;
        while (true) {
            if (g_pool.stop.load(std::memory_order_acquire)) return;
            j = g_pool.jobId.load(std::memory_order_acquire);
            if (j != lastJob) break;
            ++spins;
            if (spins > 4000) {
                std::this_thread::yield();
                spins = 3000;
            }
        }
        lastJob = j;
        int na = g_pool.nActive.load(std::memory_order_acquire);
        void (*f)(int) = g_pool.fn.load(std::memory_order_acquire);
        if (tid < na && f) {
            f(tid);
        }
        g_pool.doneCount.fetch_add(1, std::memory_order_acq_rel);
    }
}

static void poolStart(int nthreads) {
    for (int i = 1; i < nthreads; i++) {
        g_pool.threads.emplace_back(workerLoop, i);
    }
}

static inline void poolRun(void (*fn)(int), int nActive, int poolSize) {
    g_pool.fn.store(fn, std::memory_order_release);
    g_pool.nActive.store(nActive, std::memory_order_release);
    g_pool.doneCount.store(0, std::memory_order_release);
    g_pool.jobId.fetch_add(1, std::memory_order_acq_rel);
    fn(0);
    int need = poolSize - 1;
    int spins = 0;
    while (g_pool.doneCount.load(std::memory_order_acquire) < need) {
        ++spins;
        if (spins > 8000) { std::this_thread::yield(); spins = 6000; }
    }
}

static void poolStop() {
    g_pool.stop.store(1, std::memory_order_release);
    for (auto& t : g_pool.threads) if (t.joinable()) t.join();
    g_pool.threads.clear();
}

// ---------------- Graph globals ----------------
static int N;
static long long M;
static std::vector<long long> g_off;
static std::vector<int> g_adj;
static unsigned char* g_vis;
static std::vector<int> g_frontier;
static std::vector<int> g_next;
static std::atomic<int> g_nextCount;
static int g_frontSize;
static int g_activeThreads;

static std::vector<int>* g_eu;
static std::vector<int>* g_ev;
static std::vector<std::atomic<int> >* g_deg;
static std::vector<std::atomic<long long> >* g_pos;

static void countDegWorker(int tid) {
    long long m = M;
    int nt = g_activeThreads;
    long long chunk = (m + nt - 1) / nt;
    long long b = (long long)tid * chunk;
    long long e = b + chunk; if (e > m) e = m;
    if (b >= e) return;
    const int* eu = g_eu->data();
    const int* ev = g_ev->data();
    std::atomic<int>* deg = g_deg->data();
    for (long long i = b; i < e; i++) {
        deg[eu[i]].fetch_add(1, std::memory_order_relaxed);
        deg[ev[i]].fetch_add(1, std::memory_order_relaxed);
    }
}

static void fillAdjWorker(int tid) {
    long long m = M;
    int nt = g_activeThreads;
    long long chunk = (m + nt - 1) / nt;
    long long b = (long long)tid * chunk;
    long long e = b + chunk; if (e > m) e = m;
    if (b >= e) return;
    const int* eu = g_eu->data();
    const int* ev = g_ev->data();
    std::atomic<long long>* pos = g_pos->data();
    int* adj = g_adj.data();
    for (long long i = b; i < e; i++) {
        int u = eu[i], v = ev[i];
        long long pu = pos[u].fetch_add(1, std::memory_order_relaxed);
        adj[pu] = v;
        long long pv = pos[v].fetch_add(1, std::memory_order_relaxed);
        adj[pv] = u;
    }
}

static inline unsigned char visLoad(unsigned char* p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
static inline bool visTestSet(unsigned char* p) {
    unsigned char expected = 0;
    return __atomic_compare_exchange_n(p, &expected, (unsigned char)1, false,
                                       __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
}

static void bfsWorker(int tid) {
    int fs = g_frontSize;
    int nt = g_activeThreads;
    int chunk = (fs + nt - 1) / nt;
    int b = tid * chunk;
    int e = b + chunk; if (e > fs) e = fs;
    if (b >= e) return;

    const int* front = g_frontier.data();
    const long long* off = g_off.data();
    const int* adj = g_adj.data();
    unsigned char* vis = g_vis;
    int* nxt = g_next.data();

    int localBuf[1024];
    int lc = 0;

    for (int i = b; i < e; i++) {
        int u = front[i];
        long long s = off[u], t = off[u + 1];
        for (long long k = s; k < t; k++) {
            int v = adj[k];
            if (visLoad(vis + v) == 0) {
                if (visTestSet(vis + v)) {
                    localBuf[lc++] = v;
                    if (lc == 1024) {
                        int base = g_nextCount.fetch_add(lc, std::memory_order_relaxed);
                        std::memcpy(nxt + base, localBuf, sizeof(int) * (size_t)lc);
                        lc = 0;
                    }
                }
            }
        }
    }
    if (lc > 0) {
        int base = g_nextCount.fetch_add(lc, std::memory_order_relaxed);
        std::memcpy(nxt + base, localBuf, sizeof(int) * (size_t)lc);
    }
}

int main() {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int Nin;
    long long Min;
    std::cin >> Nin >> Min;
    N = Nin;
    M = Min;

    std::vector<int> eu((size_t)(M > 0 ? M : 1)), ev((size_t)(M > 0 ? M : 1));
    for (long long i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        eu[(size_t)i] = u;
        ev[(size_t)i] = v;
    }

    int hw = (int)std::thread::hardware_concurrency();
    if (hw <= 0) hw = 4;
    if (hw > MAXT) hw = MAXT;
    int poolSize = hw;

    poolStart(poolSize);

    // Build CSR in parallel
    g_eu = &eu; g_ev = &ev;
    std::vector<std::atomic<int> > deg((size_t)(N > 0 ? N : 1));
    for (int i = 0; i < N; i++) deg[i].store(0, std::memory_order_relaxed);
    g_deg = &deg;
    {
        int na = poolSize;
        if (M < 100000) na = 1;
        g_activeThreads = na;
        poolRun(countDegWorker, na, poolSize);
    }

    g_off.resize((size_t)N + 1);
    long long acc = 0;
    for (int i = 0; i < N; i++) {
        g_off[i] = acc;
        acc += deg[i].load(std::memory_order_relaxed);
    }
    g_off[N] = acc;
    g_adj.resize((size_t)(acc > 0 ? acc : 1));

    std::vector<std::atomic<long long> > pos((size_t)(N > 0 ? N : 1));
    for (int i = 0; i < N; i++) pos[i].store(g_off[i], std::memory_order_relaxed);
    g_pos = &pos;
    {
        int na = poolSize;
        if (M < 100000) na = 1;
        g_activeThreads = na;
        poolRun(fillAdjWorker, na, poolSize);
    }

    std::vector<std::atomic<int> >().swap(deg);
    std::vector<std::atomic<long long> >().swap(pos);
    std::vector<int>().swap(eu);
    std::vector<int>().swap(ev);

    // BFS
    std::vector<unsigned char> visited((size_t)(N > 0 ? N : 1), 0);
    g_vis = visited.data();

    g_frontier.resize((size_t)(N > 0 ? N : 1));
    g_next.resize((size_t)(N > 0 ? N : 1));

    std::vector<int> order;
    order.reserve((size_t)(N > 0 ? N : 1));

    if (N > 0) {
        visited[0] = 1;
        g_frontier[0] = 0;
        g_frontSize = 1;
        order.push_back(0);
    } else {
        g_frontSize = 0;
    }

    const long long PAR_EDGE_THRESHOLD = 20000;
    const long long EDGES_PER_THREAD = 8000;

    while (g_frontSize > 0) {
        const long long* off = g_off.data();
        const int* front = g_frontier.data();

        long long work = 0;
        int fs = g_frontSize;
        for (int i = 0; i < fs; i++) {
            int u = front[i];
            work += off[u + 1] - off[u];
            if (work > PAR_EDGE_THRESHOLD * 4) { work = PAR_EDGE_THRESHOLD * 4 + 1; break; }
        }

        int nt = 1;
        if (work >= PAR_EDGE_THRESHOLD) {
            long long est = work;
            nt = (int)(est / EDGES_PER_THREAD);
            if (nt > poolSize) nt = poolSize;
            if (nt > g_frontSize) nt = g_frontSize;
            if (nt < 2) nt = 2;
        }

        if (nt <= 1) {
            int cnt = 0;
            int* nxt = g_next.data();
            const int* adj = g_adj.data();
            unsigned char* vis = visited.data();
            for (int i = 0; i < fs; i++) {
                int u = front[i];
                long long s = off[u], t = off[u + 1];
                for (long long k = s; k < t; k++) {
                    int v = adj[k];
                    if (vis[v] == 0) {
                        vis[v] = 1;
                        nxt[cnt++] = v;
                    }
                }
            }
            g_nextCount.store(cnt, std::memory_order_relaxed);
        } else {
            g_nextCount.store(0, std::memory_order_relaxed);
            g_activeThreads = nt;
            poolRun(bfsWorker, nt, poolSize);
        }

        int cnt = g_nextCount.load(std::memory_order_relaxed);
        if (cnt > 0) {
            size_t oldSz = order.size();
            order.resize(oldSz + (size_t)cnt);
            std::memcpy(order.data() + oldSz, g_next.data(), sizeof(int) * (size_t)cnt);
        }
        g_frontier.swap(g_next);
        g_frontSize = cnt;
    }

    poolStop();

    // OUTPUT
    {
        std::string out;
        out.reserve(order.size() * 8 + 16);
        char tmp[16];
        for (size_t i = 0; i < order.size(); i++) {
            int v = order[i];
            int len = 0;
            if (v == 0) { tmp[len++] = '0'; }
            else {
                char rev[12]; int rl = 0;
                while (v > 0) { rev[rl++] = char('0' + v % 10); v /= 10; }
                while (rl > 0) tmp[len++] = rev[--rl];
            }
            tmp[len++] = '\n';
            out.append(tmp, (size_t)len);
        }
        fwrite(out.data(), 1, out.size(), stdout);
    }
    return 0;
}
