## How to run

```bash
cp .env.example .env   # paste your GEMINI_API_KEY
uv sync
python gen_graphs.py   # generate input graphs (experiments/bfs/inputs/)
python parallelize.py  # run the parallelisation loop
```

