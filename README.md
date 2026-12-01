# parallel-codegen-llm

Bachelor's thesis project: an LLM parallelizes a sequential BFS in C++, each answer is compiled, checked with ThreadSanitizer, compared with the sequential output and timed. Failures go back to the model in the next prompt.

## Requirements

- Linux or WSL, g++ with ThreadSanitizer
- Python 3, packages from pyproject.toml
- API keys in .env (see .env.example)

## Running

```bash
python3 gen_graphs.py 1000000
python3 parallelize.py 1000000 --models claude-sonnet-4-6
python3 parallelize.py --help
```

## Layout

- parallelize.py: the pipeline
- gen_graphs.py: test graphs
- experiments/bfs/: sequential BFS, reference parallel BFS, first manual experiment
- runs/: results of every run (JSON)
- scaling/: scaling experiment and control measurements
- crossval/: cross-verification of the generated programs
