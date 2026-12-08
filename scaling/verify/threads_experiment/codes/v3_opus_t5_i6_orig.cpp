#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() ((void)0)
#endif

// ---------------- Fast stdin streambuf override ----------------
// A custom streambuf that reads the whole of stdin at once, so that
// "std::cin >> u >> v" is fast while keeping the reference structure.
namespace fastin {
    static std::string storage;

    struct WholeBuf : std::streambuf {
        WholeBuf(char* b, size_t n) { setg(b, b, b + n); }
    };
    static WholeBuf* buf = nullptr;

    static void install() {
        const size_t CHUNK = 1 << 22;
        size_t len = 0;
        storage.resize(CHUNK);
        while (true) {
            if (storage.size() - len < CHUNK) storage.resize(storage.size() * 2);
            size_t got = fread(&storage[len], 1, storage.size() - len, stdin);
            len += got;
            if (got == 0) break;
        }
        storage.resize(len);
        buf = new WholeBuf(&storage[0], storage.size());
        std::cin.rdbuf(buf);
    }
}

// ---------------- Spin barrier (cheap for tiny levels) ----------------
class SpinBarrier {
public:
    explicit SpinBarrier(int n) : total_(n) {
        count_.store(n, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
    }
    void wait() {
        unsigned g = gen_.load(std::memory_order_acquire);
        if (count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            count_.store(total_, std::memory_order_relaxed);
            gen_.store(g + 1, std::memory_order_release);
        } else {
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == g) {
                if (++spins < 512) CPU_PAUSE();
                else std::this_thread::yield();
            }
        }
    }
private:
    int total_;
    std::atomic<int> count_;
    std::atomic<unsigned> gen_;
};

int main() {
    fastin::install();

    int N, M;
    std::cin >> N >> M;

    std::vector<int> eu((size_t)M), ev((size_t)M);
    std::vector<int> deg((size_t)N + 1, 0);

    for (int i = 0; i < M; i++) {
        int u, v;
        std::cin >> u >> v;
        eu[i] = u;
        ev[i] = v;
        if (u >= 0 && u < N) deg[u]++;
        if (v >= 0 && v < N) deg[v]++;
    }

    // ---------------- CSR build ----------------
    std::vector<long long> off((size_t)N + 1, 0);
    for (int i = 0; i < N; i++) off[i + 1] = off[i] + deg[i];
    std::vector<int> adj((size_t)off[N]);
    {
        std::vector<long long> cur(off.begin(), off.end() - 1);
        for (int i = 0; i < M; i++) {
            int u = eu[i], v = ev[i];
            if (u >= 0 && u < N && v >= 0 && v < N) {
                adj[(size_t)cur[u]++] = v;
                adj[(size_t)cur[v]++] = u;
            }
        }
    }
    eu.clear(); eu.shrink_to_fit();
    ev.clear(); ev.shrink_to_fit();
    deg.clear(); deg.shrink_to_fit();

    // ---------------- Parallel BFS ----------------
    int nthreads = (int)std::thread::hardware_concurrency();
    if (nthreads <= 0) nthreads = 4;
    if (nthreads > 16) nthreads = 16;
    if (N < 4096) nthreads = 1;

    std::vector<unsigned char> visitedRaw((size_t)N, 0);
    unsigned char* visited = visitedRaw.data();
    std::atomic<unsigned char>* av =
        reinterpret_cast<std::atomic<unsigned char>*>(visited);

    std::vector<int> frontier;
    std::vector<int> nextFrontier;
    std::vector<int> order;
    if (N > 0) {
        frontier.reserve(1024);
        order.reserve((size_t)N);
        visited[0] = 1;
        frontier.push_back(0);
        order.push_back(0);
    }

    const long long* offp = off.data();
    const int* adjp = adj.data();

    // Threshold under which a level is processed sequentially by the
    // coordinator thread (avoids barrier/wakeup cost on path-like graphs).
    const size_t PAR_THRESHOLD = 2048;

    struct alignas(64) LocalBuf {
        std::vector<int> v;
        char pad[64];
    };
    std::vector<LocalBuf> local((size_t)nthreads);

    std::atomic<size_t> cursor(0);
    std::atomic<int> phase(0);   // 0 = keep going, 1 = terminate
    std::atomic<bool> parallelLevel(false);
    SpinBarrier barrier(nthreads);

    auto expandRange = [&](size_t start, size_t stop, std::vector<int>& out) {
        for (size_t i = start; i < stop; i++) {
            int u = frontier[i];
            long long b = offp[u], e = offp[u + 1];
            for (long long j = b; j < e; j++) {
                int v = adjp[(size_t)j];
                if (av[v].load(std::memory_order_relaxed) == 0) {
                    unsigned char expected = 0;
                    if (av[v].compare_exchange_strong(
                            expected, (unsigned char)1,
                            std::memory_order_relaxed,
                            std::memory_order_relaxed)) {
                        out.push_back(v);
                    }
                }
            }
        }
    };

    // Worker threads (tid >= 1) only participate in "parallel levels".
    auto worker = [&](int tid) {
        std::vector<int>& mine = local[(size_t)tid].v;
        while (true) {
            barrier.wait();                         // level start
            if (phase.load(std::memory_order_acquire) == 1) return;
            mine.clear();
            size_t fsize = frontier.size();
            const size_t GRAIN = 128;
            while (true) {
                size_t start = cursor.fetch_add(GRAIN, std::memory_order_relaxed);
                if (start >= fsize) break;
                size_t stop = start + GRAIN;
                if (stop > fsize) stop = fsize;
                expandRange(start, stop, mine);
            }
            barrier.wait();                         // level end
        }
    };

    std::vector<std::thread> threads;
    if (N > 0 && nthreads > 1) {
        threads.reserve((size_t)nthreads - 1);
        for (int t = 1; t < nthreads; t++) threads.emplace_back(worker, t);
    }

    if (N > 0) {
        std::vector<int>& mine0 = local[0].v;
        while (!frontier.empty()) {
            if (nthreads == 1 || frontier.size() < PAR_THRESHOLD) {
                // Sequential level: no barrier traffic, no wakeups.
                nextFrontier.clear();
                expandRange(0, frontier.size(), nextFrontier);
            } else {
                cursor.store(0, std::memory_order_relaxed);
                phase.store(0, std::memory_order_release);
                barrier.wait();                     // release workers

                mine0.clear();
                size_t fsize = frontier.size();
                const size_t GRAIN = 128;
                while (true) {
                    size_t start = cursor.fetch_add(GRAIN, std::memory_order_relaxed);
                    if (start >= fsize) break;
                    size_t stop = start + GRAIN;
                    if (stop > fsize) stop = fsize;
                    expandRange(start, stop, mine0);
                }

                barrier.wait();                     // all workers done

                size_t total = 0;
                for (int t = 0; t < nthreads; t++) total += local[(size_t)t].v.size();
                nextFrontier.clear();
                nextFrontier.reserve(total);
                for (int t = 0; t < nthreads; t++) {
                    std::vector<int>& lv = local[(size_t)t].v;
                    nextFrontier.insert(nextFrontier.end(), lv.begin(), lv.end());
                }
            }
            order.insert(order.end(), nextFrontier.begin(), nextFrontier.end());
            frontier.swap(nextFrontier);
        }
    }

    if (!threads.empty()) {
        phase.store(1, std::memory_order_release);
        barrier.wait();                             // wake workers to exit
        for (auto& th : threads) th.join();
    }

    // OUTPUT
    {
        std::string out;
        out.reserve(order.size() * 8 + 16);
        char tmp[16];
        for (int v : order) {
            int len = 0;
            if (v == 0) {
                tmp[len++] = '0';
            } else {
                int x = v;
                char rev[12];
                int rl = 0;
                while (x > 0) { rev[rl++] = char('0' + x % 10); x /= 10; }
                while (rl > 0) tmp[len++] = rev[--rl];
            }
            tmp[len++] = '\n';
            out.append(tmp, (size_t)len);
        }
        fwrite(out.data(), 1, out.size(), stdout);
    }
    return 0;
}
