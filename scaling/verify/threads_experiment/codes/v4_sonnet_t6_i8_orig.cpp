#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <cstring>
#include <mutex>
#include <condition_variable>

static const int NUM_THREADS = 16;

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int N, M;
    std::cin >> N >> M;
    std::vector<int> deg(N, 0);
    std::vector<int> eu(M), ev(M);
    for (int i = 0; i < M; i++) {
        int u, v; std::cin >> u >> v;
        eu[i]=u; ev[i]=v; deg[u]++; deg[v]++;
    }
    std::vector<int> off(N+1,0);
    for(int i=0;i<N;i++) off[i+1]=off[i]+deg[i];
    std::vector<int> adj(off[N]);
    {
        std::vector<int> pos(off.begin(),off.end());
        for(int i=0;i<M;i++){
            adj[pos[eu[i]]++]=ev[i];
            adj[pos[ev[i]]++]=eu[i];
        }
    }
    eu.clear(); ev.clear(); deg.clear();

    std::vector<std::atomic<uint8_t>> visited(N);
    for(int i=0;i<N;i++) visited[i].store(0,std::memory_order_relaxed);
    visited[0].store(1,std::memory_order_relaxed);

    std::vector<int> fa(N), fb(N);
    int* cur=fa.data(), *nxt=fb.data();
    int csz=1; cur[0]=0;
    std::vector<int> order; order.reserve(N);

    std::atomic<int> ns{0};
    const int* g_adj = adj.data();
    const int* g_off = off.data();
    std::atomic<uint8_t>* g_vis = visited.data();

    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    int g_phase_val = 0;
    bool g_shutdown_flag = false;
    const int* g_frontier = nullptr;
    int* g_next = nullptr;
    int g_fsz = 0, g_na = 0;
    std::atomic<int> g_bar{0};

    static const int BUF_SIZE = 1024;

    auto process=[&](int tid, int na, int fsz, const int* frontier, int* next){
        int block=(fsz+na-1)/na;
        int start=tid*block, end=std::min(start+block,fsz);
        int buf[BUF_SIZE], cnt=0;
        for(int i=start;i<end;i++){
            int u=frontier[i];
            for(int j=g_off[u];j<g_off[u+1];j++){
                int nb=g_adj[j];
                uint8_t ex=0;
                if(g_vis[nb].compare_exchange_strong(ex,1,std::memory_order_relaxed,std::memory_order_relaxed)){
                    buf[cnt++]=nb;
                    if(cnt==BUF_SIZE){
                        int b=ns.fetch_add(BUF_SIZE,std::memory_order_relaxed);
                        memcpy(next+b,buf,BUF_SIZE*sizeof(int));
                        cnt=0;
                    }
                }
            }
        }
        if(cnt){
            int b=ns.fetch_add(cnt,std::memory_order_relaxed);
            memcpy(next+b,buf,cnt*sizeof(int));
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(NUM_THREADS-1);
    for(int t=0;t<NUM_THREADS-1;t++){
        workers.emplace_back([&,t](){
            int my_phase=0;
            while(true){
                const int* frontier;
                int* next;
                int fsz, na;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_work.wait(lk,[&]{ return g_phase_val!=my_phase || g_shutdown_flag; });
                    if(g_shutdown_flag) return;
                    my_phase=g_phase_val;
                    frontier=g_frontier; next=g_next; fsz=g_fsz; na=g_na;
                }
                if(t < na-1) process(t, na, fsz, frontier, next);
                if(g_bar.fetch_add(1,std::memory_order_acq_rel)+1 == NUM_THREADS-1){
                    cv_done.notify_one();
                }
            }
        });
    }

    // Compute edge count of frontier
    auto frontier_edges = [&](const int* frontier, int fsz) -> long long {
        long long e = 0;
        for(int i=0;i<fsz;i++) e += off[frontier[i]+1]-off[frontier[i]];
        return e;
    };

    static const long long PAR_EDGE_THRESHOLD = 50000LL;
    int cur_phase=0;

    while(csz>0){
        for(int i=0;i<csz;i++) order.push_back(cur[i]);
        ns.store(0,std::memory_order_relaxed);

        long long edges = frontier_edges(cur, csz);

        if(edges < PAR_EDGE_THRESHOLD){
            int buf[BUF_SIZE], cnt=0;
            for(int i=0;i<csz;i++){
                int u=cur[i];
                for(int j=off[u];j<off[u+1];j++){
                    int nb=adj[j]; uint8_t ex=0;
                    if(visited[nb].compare_exchange_strong(ex,1,std::memory_order_relaxed,std::memory_order_relaxed)){
                        buf[cnt++]=nb;
                        if(cnt==BUF_SIZE){
                            int b=ns.fetch_add(BUF_SIZE,std::memory_order_relaxed);
                            memcpy(nxt+b,buf,BUF_SIZE*sizeof(int));
                            cnt=0;
                        }
                    }
                }
            }
            if(cnt){
                int b=ns.fetch_add(cnt,std::memory_order_relaxed);
                memcpy(nxt+b,buf,cnt*sizeof(int));
            }
        } else {
            int na=NUM_THREADS;
            g_bar.store(0,std::memory_order_relaxed);
            cur_phase++;
            {
                std::lock_guard<std::mutex> lk(mtx);
                g_frontier=cur; g_next=nxt; g_fsz=csz; g_na=na;
                g_phase_val=cur_phase;
            }
            cv_work.notify_all();
            // Main thread takes slot NUM_THREADS-1
            process(NUM_THREADS-1, na, csz, cur, nxt);
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_done.wait(lk,[&]{ return g_bar.load(std::memory_order_acquire)==NUM_THREADS-1; });
            }
        }

        int s=ns.load(std::memory_order_relaxed);
        std::swap(cur,nxt); csz=s;
    }

    {
        std::lock_guard<std::mutex> lk(mtx);
        g_shutdown_flag=true;
    }
    cv_work.notify_all();
    for(auto& th:workers) th.join();

    // OUTPUT
    for(int v:order) std::cout<<v<<"\n";
    return 0;
}
