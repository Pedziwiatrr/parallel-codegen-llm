# Parallel codegen LLM

MVP pipeline that takes a sequential C++ BFS implementation, sends it to Gemini 2.5 Pro, receives a parallelised version using `std::thread`, compiles it with ThreadSanitizer, and runs it against three graph topologies (random, binary tree, linear chain). If the output diverges from the reference, a data race is detected, compilation fails, or the parallel version is slower than sequential, structured feedback is sent back to the model for a fix — up to five iterations. Each run's full prompt/response/evaluation history is saved as JSON.

## How to run

```bash
cp .env.example .env   # paste your GEMINI_API_KEY
uv sync
python gen_graphs.py   # generate input graphs (experiments/bfs/inputs/)
python parallelize.py  # run the parallelisation loop
```

---

Praca inżynierska, Politechnika Warszawska, 2026.  
Autor: Michał Pędziwiatr  
Promotor: dr hab. inż. Wiktor Daszczuk
