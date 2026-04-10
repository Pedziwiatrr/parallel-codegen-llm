#include <iostream>
#include <vector>
#include <queue>
#include <chrono>
#include <random>
#include <thread>               // Do użycia std::thread
#include <mutex>                // Do użycia std::mutex, std::unique_lock, std::lock_guard
#include <condition_variable>   // Do użycia std::condition_variable
#include <atomic>               // Do użycia std::atomic
#include <functional>           // Do użycia std::ref, std::cref

using namespace std;

// Funkcja robocza wykonująca część przeszukiwania BFS
void bfs_worker(const vector<vector<int>>& adj,
                vector<atomic<bool>>& visited,
                vector<int>& res, mutex& res_mutex,
                queue<int>& q, mutex& q_mutex, condition_variable& q_cv,
                atomic<int>& active_tasks_count) {
    while (true) {
        int curr = -1;
        { // Zakres dla unique_lock, chroniący operacje na kolejce
            unique_lock<mutex> lock(q_mutex);

            // Czekaj, aż w kolejce pojawi się praca LUB wszystkie zadania zostaną przetworzone
            // I kolejka jest pusta (warunek zakończenia BFS).
            q_cv.wait(lock, [&]{ 
                return !q.empty() || (active_tasks_count.load() == 0 && q.empty()); 
            });

            // Warunek zakończenia: jeśli kolejka jest pusta ORAZ nie ma aktywnych zadań,
            // to algorytm BFS jest zakończony.
            if (q.empty() && active_tasks_count.load() == 0) {
                // Przed zakończeniem pracy, powiadom wszystkie inne wątki.
                // To zapewnia, że jeśli inne wątki czekają na q_cv, zostaną obudzone,
                // sprawdzą warunek zakończenia i również wyjdą. Zapobiega to zakleszczeniom.
                q_cv.notify_all(); 
                return; // Zakończ wątek roboczy
            }

            // Jeśli doszliśmy tutaj, kolejka nie jest pusta, więc pobieramy węzeł do przetworzenia.
            curr = q.front();
            q.pop();
        } // Blokada q_mutex jest automatycznie zwalniana po wyjściu z zakresu

        // Dodaj bieżący węzeł do wektora wyników. Ta operacja musi być chroniona
        // przez mutex, ponieważ wiele wątków będzie jednocześnie dodawać do 'res'.
        {
            lock_guard<mutex> lock(res_mutex);
            res.push_back(curr);
        }

        // Przeglądaj sąsiadów bieżącego węzła
        for (int x : adj[curr]) {
            bool expected = false;
            // Atomowo sprawdź, czy sąsiad 'x' został odwiedzony. Jeśli nie, oznacz go jako odwiedzonego.
            // compare_exchange_strong wykonuje atomową operację odczytu-modyfikacji-zapisu.
            // Jeśli 'visited[x]' było 'false', zostanie ustawione na 'true', a warunek będzie prawdziwy.
            if (visited[x].compare_exchange_strong(expected, true)) {
                // Jeśli 'x' został właśnie odwiedzony po raz pierwszy, dodaj go do kolejki
                {
                    lock_guard<mutex> lock(q_mutex); // Chroń operację dodawania do kolejki
                    q.push(x);
                }
                // Zwiększ licznik aktywnych zadań: 'x' to teraz nowe zadanie w kolejce lub w trakcie przetwarzania.
                active_tasks_count.fetch_add(1); 
                q_cv.notify_one(); // Powiadom jeden oczekujący wątek, że jest dostępna nowa praca
            }
        }
        // To zadanie (przetwarzanie 'curr' i wszystkich jego sąsiadów) jest teraz zakończone.
        // Zmniejsz licznik aktywnych zadań.
        active_tasks_count.fetch_sub(1); 
    }
}

// Główna funkcja równoległego algorytmu BFS
vector<int> bfs(vector<vector<int>>& adj) {
    int V = adj.size();

    // Zasoby współdzielone, do których wiele wątków będzie miało dostęp
    // Tablica 'visited': każdy element to atomowa zmienna boolowska,
    // co pozwala na współbieżne odczyty i zapisy.
    vector<atomic<bool>> visited(V); // std::atomic<bool> jest domyślnie inicjowane na 'false'.
    
    // Wektor 'res': Przechowuje kolejność przejścia BFS. Chroniony przez 'res_mutex'.
    vector<int> res;
    res.reserve(V); // Pre-alokacja pamięci, aby zmniejszyć liczbę realokacji i rywalizację.
    mutex res_mutex; 

    // 'q': Współdzielona kolejka pracy dla węzłów do przetworzenia. Chroniona przez 'q_mutex'.
    queue<int> q;
    mutex q_mutex; 
    
    // 'q_cv': Zmienna warunkowa do sygnalizowania wątkom roboczym, gdy w 'q' jest nowa praca.
    condition_variable q_cv; 

    // 'active_tasks_count': Atomowy licznik śledzący liczbę węzłów aktualnie
    // znajdujących się w kolejce LUB przetwarzanych przez wątki robocze.
    // Gdy jego wartość spadnie do 0, BFS jest zakończony.
    atomic<int> active_tasks_count(0); 

    int src = 0; // Węzeł początkowy dla BFS, zazwyczaj 0.

    // Inicjalizacja BFS poprzez dodanie węzła początkowego do kolejki.
    visited[src].store(true); // Oznacz węzeł początkowy jako odwiedzony
    {
        lock_guard<mutex> lock(q_mutex);
        q.push(src); // Dodaj węzeł początkowy do kolejki
    }
    active_tasks_count.store(1); // Jedno początkowe zadanie dla węzła źródłowego

    // Określ liczbę wątków roboczych na podstawie dostępnej konkurencji sprzętowej.
    const int num_threads = std::thread::hardware_concurrency();
    vector<thread> workers;

    // Utwórz i uruchom wątki robocze
    for (int i = 0; i < num_threads; ++i) {
        workers.emplace_back(bfs_worker, cref(adj), ref(visited), ref(res), ref(res_mutex),
                             ref(q), ref(q_mutex), ref(q_cv), ref(active_tasks_count));
    }

    // Po ustawieniu początkowej pracy i wątków, obudź wszystkie wątki robocze.
    // Będą one rywalizować o pracę w kolejce.
    q_cv.notify_all(); 

    // Główny wątek czeka na zakończenie pracy wszystkich wątków roboczych.
    // Logika zakończenia jest obsługiwana wspólnie przez same wątki robocze
    // za pośrednictwem 'active_tasks_count' i 'q_cv'.
    for (thread& t : workers) {
        t.join();
    }

    return res;
}

int main() {
    const int V = 100000;
    vector<vector<int>> adj(V);
    mt19937 rng(67);
    uniform_int_distribution<int> dist(0, V - 1);

    // Budowanie losowego grafu. Oryginalny kod generuje graf nieskierowany
    // i może dodawać duplikaty krawędzi między dwoma węzłami, jeśli 'dist(rng)'
    // zwraca ten sam cel wielokrotnie dla danego źródła 'i'. To zachowanie
    // zostało zachowane zgodnie z instrukcją problemu, aby zachować identyczny main.
    for (int i = 0; i < V; i++) {
        for (int j = 0; j < 8; j++) { // Każdy węzeł próbuje połączyć się z 8 losowymi celami
            int target = dist(rng);
            if (target != i) { // Unikaj pętli własnych
                // Dodaj krawędź (i, target) i (target, i) dla grafu nieskierowanego
                adj[i].push_back(target);
                adj[target].push_back(i);
            }
        }
    }

    auto t0 = chrono::high_resolution_clock::now();
    auto result = bfs(adj);
    auto t1 = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> ms = t1 - t0;

    cout << "BFS time: " << ms.count() << " ms\n";
    cout << "Visited vertices: " << result.size() << "\n";

    return 0;
}