## How to run

```bash
cp .env.example .env   # paste your GEMINI_API_KEY
uv sync
python3 gen_graphs.py   # generate input graphs (experiments/bfs/inputs/)
python3 parallelize.py  # run the parallelisation loop
```

