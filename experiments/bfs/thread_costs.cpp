// Thread start-up and barrier costs for parallelize.py --thread-costs, medians in microseconds.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double spawn_join(int k) {
    std::vector<double> times;
    for (int rep = 0; rep < 200; rep++) {
        auto t0 = Clock::now();
        std::vector<std::thread> pool;
        for (int i = 0; i < k; i++) pool.emplace_back([] {});
        for (auto& t : pool) t.join();
        times.push_back(us_since(t0));
    }
    return median(times);
}

struct SpinBarrier {
    int k;
    std::atomic<int> waiting{0};
    std::atomic<int> phase{0};
    explicit SpinBarrier(int k) : k(k) {}
    void wait() {
        int p = phase.load(std::memory_order_acquire);
        if (waiting.fetch_add(1, std::memory_order_acq_rel) == k - 1) {
            waiting.store(0, std::memory_order_relaxed);
            phase.store(p + 1, std::memory_order_release);
        } else {
            while (phase.load(std::memory_order_acquire) == p) {
            }
        }
    }
};

struct CvBarrier {
    int k;
    int waiting = 0;
    int phase = 0;
    std::mutex m;
    std::condition_variable cv;
    explicit CvBarrier(int k) : k(k) {}
    void wait() {
        std::unique_lock<std::mutex> lock(m);
        int p = phase;
        if (++waiting == k) {
            waiting = 0;
            phase++;
            cv.notify_all();
        } else {
            cv.wait(lock, [&] { return phase != p; });
        }
    }
};

// The first crossing is not timed.
template <class Barrier>
static double crossing(int k, int crossings) {
    std::vector<double> times;
    for (int rep = 0; rep < 5; rep++) {
        Barrier b(k);
        std::vector<std::thread> pool;
        for (int i = 1; i < k; i++) {
            pool.emplace_back([&] {
                for (int c = 0; c <= crossings; c++) b.wait();
            });
        }
        b.wait();
        auto t0 = Clock::now();
        for (int c = 0; c < crossings; c++) b.wait();
        times.push_back(us_since(t0) / crossings);
        for (auto& t : pool) t.join();
    }
    return median(times);
}

int main(int argc, char** argv) {
    for (int a = 1; a < argc; a++) {
        int k = std::max(1, std::atoi(argv[a]));
        std::printf("spawn_join %d %.3f\n", k, spawn_join(k));
        std::printf("spin_barrier %d %.3f\n", k, crossing<SpinBarrier>(k, 20000));
        std::printf("cv_barrier %d %.3f\n", k, crossing<CvBarrier>(k, 2000));
    }
    return 0;
}
