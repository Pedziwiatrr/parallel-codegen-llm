#include <iostream>
#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>

using namespace std;

class Graph {
    int V;
    vector<vector<int>> adj;

public:
    Graph(int V) : V(V), adj(V) {}

    void addEdge(int u, int v) {
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    // -------------------------------------------------------
    // Sekwencyjny BFS (referencja)
    // -------------------------------------------------------
    void BFS_sequential(int startVertex) {
        vector<bool> visited(V, false);
        queue<int> q;
        visited[startVertex] = true;
        q.push(startVertex);

        while (!q.empty()) {
            int curr = q.front(); q.pop();

            volatile int dummy = 0;
            for (int i = 0; i < 1000; i++) dummy++;

            for (int nb : adj[curr]) {
                if (!visited[nb]) {
                    visited[nb] = true;
                    q.push(nb);
                }
            }
        }
    }

    // -------------------------------------------------------
    // Współbieżny BFS – level-synchronous
    //
    // Idea:
    //   • Dzielimy wierzchołki bieżącego poziomu na chunki.
    //   • Każdy wątek przetwarza swój chunk (symulacja obciążenia
    //     + zbieranie sąsiadów do lokalnego bufora).
    //   • Po zakończeniu poziomu scalamy lokalne bufory
    //     w jeden „następny poziom" i powtarzamy.
    //   • `visited` jest wektorem atomów → brak wyścigów,
    //     bez globalnego locka na całą strukturę.
    // -------------------------------------------------------
    void BFS_parallel(int startVertex) {
        const int numThreads = static_cast<int>(thread::hardware_concurrency());

        // atomic<bool> zamiast vector<bool>, żeby wiele wątków
        // mogło bezpiecznie wykonywać CAS (compare-and-swap)
        vector<atomic<bool>> visited(V);
        for (auto& a : visited) a.store(false, memory_order_relaxed);

        visited[startVertex].store(true, memory_order_relaxed);

        // Bieżący poziom BFS
        vector<int> currentLevel = {startVertex};

        while (!currentLevel.empty()) {
            const int levelSize = static_cast<int>(currentLevel.size());

            // Lokalne bufory każdego wątku – eliminują potrzebę
            // globalnego locka przy dodawaniu nowych wierzchołków
            vector<vector<int>> localNextLevel(numThreads);

            // Dzielimy wierzchołki poziomu między wątki
            auto worker = [&](int threadId) {
                // Chunk: ciągły przedział indeksów w currentLevel
                int chunkSize = (levelSize + numThreads - 1) / numThreads;
                int start     = threadId * chunkSize;
                int end       = min(start + chunkSize, levelSize);

                vector<int>& myNext = localNextLevel[threadId];

                for (int idx = start; idx < end; idx++) {
                    int curr = currentLevel[idx];

                    // Symulacja obciążenia – identyczna jak w seq.
                    volatile int dummy = 0;
                    for (int i = 0; i < 1000; i++) dummy++;

                    for (int nb : adj[curr]) {
                        // exchange(true) zwraca starą wartość;
                        // jeśli false → my pierwsi, dodajemy do kolejki
                        bool alreadyVisited = visited[nb].exchange(
                            true, memory_order_acq_rel);
                        if (!alreadyVisited) {
                            myNext.push_back(nb);
                        }
                    }
                }
            };

            // Uruchamiamy wątki
            vector<thread> threads;
            threads.reserve(numThreads);
            for (int t = 0; t < numThreads; t++)
                threads.emplace_back(worker, t);
            for (auto& th : threads)
                th.join();

            // Scalamy lokalne bufory → następny poziom
            // (wykonywane przez główny wątek, brak wyścigu)
            vector<int> nextLevel;
            for (auto& buf : localNextLevel)
                for (int v : buf)
                    nextLevel.push_back(v);

            currentLevel = move(nextLevel);
        }
    }
};

// -------------------------------------------------------
// main – porównanie czasów obu wersji
// -------------------------------------------------------
int main() {
    const int numVertices = 10000;
    Graph g(numVertices);
    for (int i = 0; i < numVertices - 1; i++)
        g.addEdge(i, i + 1);

    // --- Sekwencyjny ---
    auto t0 = chrono::high_resolution_clock::now();
    g.BFS_sequential(0);
    auto t1 = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> seqMs = t1 - t0;
    cout << "Sekwencyjny BFS:   " << seqMs.count() << " ms\n";

    // --- Współbieżny ---
    auto t2 = chrono::high_resolution_clock::now();
    g.BFS_parallel(0);
    auto t3 = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> parMs = t3 - t2;
    cout << "Współbieżny BFS:   " << parMs.count() << " ms\n";

    cout << "Przyspieszenie:    "
         << seqMs.count() / parMs.count() << "x\n";

    return 0;
}