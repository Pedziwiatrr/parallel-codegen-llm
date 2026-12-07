# parallel-codegen-llm

An LLM parallelizes a sequential BFS written in C++. The pipeline compiles each answer, checks it with ThreadSanitizer, compares its output with the sequential program, times it and sends the failures back to the model in the next prompt.

## Requirements

- Linux or WSL 2
- g++ with C++17 and ThreadSanitizer support (the runs used g++ 11.4)
- Python 3.11 or newer, as declared in pyproject.toml
- Python packages anthropic, google-genai and python-dotenv (pyproject.toml, uv.lock)
- matplotlib, only for scaling/plots.py
- API keys in .env: ANTHROPIC_API_KEY for Claude models, GEMINI_API_KEY for Gemini models

## Setup

On Ubuntu or WSL, in the repository root:

```bash
sudo apt install g++
uv sync
source .venv/bin/activate
cp .env.example .env
```

Without uv, install the three packages with pip in a virtual environment. Put the keys in .env. Run all commands from the repository root because the scripts use relative paths.

## Usage

```bash
python3 gen_graphs.py 1000000
python3 parallelize.py 1000000 --models claude-sonnet-4-6 --trials 3
python3 parallelize.py --help
```

gen_graphs.py writes random.txt, tree.txt, line.txt and disconnected.txt with N vertices to experiments/bfs/inputs_N/, or to experiments/bfs/inputs/ for the default N of 100000. parallelize.py generates missing graphs itself.

Arguments of parallelize.py:

- graph_n: vertices per test graph (default 100000)
- --models: models to run, any key of CLAUDE_MODELS in parallelize.py or a gemini-* name (default claude-haiku-4-5-20251001 claude-sonnet-4-6 gemini-2.5-flash claude-opus-5-5)
- --trials: trials per model (default 8)
- --thinking: extended thinking for Claude models, with their largest output limit
- --effort: effort of Claude models (low, medium, high, xhigh or max), also sent without --thinking
- --thread-env: programs read PGLLM_THREADS and are also timed at each --thread-counts value
- --thread-counts: thread counts for --thread-env and --thread-costs (default 4 8 16)
- --thread-costs: measures thread start-up and barrier costs once and adds them to the test setup
- --cores-info: adds the number of physical cores to the test setup (on by default with --thread-env)
- --no-cores-info: leaves the number of physical cores out with --thread-env

## Pipeline

A run executes --trials trials per model. A trial has up to MAX_ITERATIONS (8) iterations. One iteration:

1. Send the prompt to the model. The first prompt holds experiments/bfs/sequential_v5.cpp, the test setup and the acceptance criteria.
2. Take the cpp code block from the answer.
3. Measure the sequential baseline again on every graph as the median of SEQ_REPS (5) runs.
4. Compile the program with g++ -std=c++17 -O2 -pthread and ThreadSanitizer.
5. Insert timers with scaling/instrument.py and compile again without ThreadSanitizer.
6. On each graph run the ThreadSanitizer build once, then the timed build PAR_REPS (3) times, and compare the output with the sequential output.
7. Give each graph an outcome. OK needs a successful compilation, no ThreadSanitizer report, matching output and, on random, tree and line, a speedup of at least the graph's value in SPEEDUP_THRESHOLDS (random 1.1, tree 1.0, line 0.85). disconnected is checked for correctness only.
8. If every graph is OK the trial ends. Otherwise the next prompt holds the code and its failures.

## Output

Each run writes two JSON files to runs/, named after its start time:

- runs/YYYYMMDD_HHMMSS.json: the whole run, rewritten after every trial
- runs/YYYYMMDD_HHMMSS_summary.json: successes, iterations to success and failure types per model

Main fields of the run file:

- prompt_version, models, num_trials, graph_n, claude_settings, thread_env: settings of the run
- sequential_baseline_startup: sequential times measured before the first trial
- trials[]: model, trial, success, iterations_used, failure_type, best_iteration, best_outcome
- trials[].history[]: iteration, prompt, response, usage, baseline, evaluation
- evaluation: results per graph, keyed by file name such as random.txt

Fields of one graph in evaluation:

- outcome: OK, SLOWER, MISMATCH, TIMEOUT, OOM, TSAN_RACE, TSAN_TIMEOUT, COMPILE_FAIL, INSTRUMENT_FAIL, NO_TIMING or SKIPPED
- compile_ok, tsan_clean, output_matches: results of the checks
- sequential_ms, parallel_ms: median traversal times in milliseconds
- print_excess_ms: time of the output section above the sequential program
- parallel_scored_ms: parallel_ms plus print_excess_ms. The speedup is sequential_ms divided by this value.
- parallel_ms_runs, print_ms_runs: single timed runs
- compile_stderr, tsan_stderr, output_diff: error details sent back to the model
- thread_runs: the same timings for each --thread-counts value, only with --thread-env

Older run files have fewer fields. Some early runs also left _partial or _aborted files. Binaries and temporary sources go to ~/.cache/pgllm/.

## Results

- runs/: raw run files of every pipeline version
- results_all_runs.csv: one row per run and model for the v2 to v4 runs and the reference BFS
- scaling/results.csv and scaling/metadata.json: timings of the programs in scaling/extracted/ on graphs of growing size
- scaling/verify/: control measurements (reference BFS, ThreadSanitizer cost, program phases, graph reading share)
- crossval/: cross-verification, with the sampled programs in sample.json, the model answers in results.jsonl and the comparison in summary.csv

Git tags v2, v3, v4 and v5 mark pipeline versions 2 to 5. The tag number matches prompt_version in the run files. The current version 6 has no tag.

## Layout

```
parallelize.py            pipeline
gen_graphs.py             test graphs
pyproject.toml, uv.lock   Python dependencies
.env.example              API key template
results_all_runs.csv      summary of the v2 to v4 runs
experiments/bfs/
  sequential_v5.cpp       sequential BFS given to the models from v5
  sequential.cpp          sequential BFS of v1 to v4
  thread_costs.cpp        thread cost benchmark for --thread-costs
  sequential/             sequential BFS of the first manual experiment
  parallel/               programs of the first manual experiment and the reference parallel BFS
runs/                     run files
scaling/                  scaling experiment, with instrument.py used by the pipeline
  extracted/              programs taken from the run files
  verify/                 control measurements
crossval/                 cross-verification of the generated programs
```
