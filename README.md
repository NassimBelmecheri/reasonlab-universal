# ReasonLab Universal 2.0 • verified repository reasoning prototype

## Plug-and-play installation

From this directory:

    python -m pip install -e .

Then use the same core with Copilot CLI:

    reasonlab "add request tracing without changing public APIs" \
        --root . --model mai-code-2-flash --apply

The public Python API is also available:

    from reasonlab_universal import CopilotCLI, RepositoryAgent, RepositoryIndex

`CopilotCLI` is one provider. `OpenAICompatibleProvider` supports compatible chat
gateways, and `CommandProvider` adapts any agent CLI that accepts a prompt argument
or stdin. This keeps repository reasoning, verification, abstraction memory, and
search control independent of the model vendor.

Repository reasoning can use explicit roles:

    reasonlab "refactor the storage layer" --root . --orchestrate --apply

The orchestrator separates planning, repository research, coding, verification, and
critique. `RepositoryGraph` tracks import relationships, reverse impact, symbols, and
candidate tests. `ParallelSearch` evaluates bounded hypotheses concurrently, while
`evaluation.py` provides paired repeated runs and Wilson confidence intervals.

Use with CPython 3.11+. Linux hosts use libseccomp when available for a strong worker
sandbox. Windows and other hosts use an AST/import-restricted compatibility worker;
that mode is not a hostile-code security boundary. NumPy is needed only for the
optional ARC baseline.

    python -m unittest -q
    python engine.py example.json --bank bank.json
    python repair.py sample.py is_adult example.json > fix.patch
    git apply --check fix.patch
    python coding.py
    python bench.py --baseline
    python universal.py "describe the requested repository change" --root .

## Function-level contract

engine.py consumes a JSON goal, optional Python source defining solve(x), and nonempty examples containing input and output. Use lists or dictionaries to bundle arguments. It checks the original implementation, revalidates recent functions from an optional local bank, tries up to 24 single AST changes per proposal, then optionally asks a model for a new Python implementation. Failed examples and execution errors drive retries. It returns the first passing implementation, a unified diff on stdout and a JSON trace in result.json. The bank contains plain source and should stay project-local. The optional abstraction
library now stores verified solutions with evidence, and the search controller tracks
strategy reward and cost in `.reasonlab/`.

repair.py extracts a standalone top-level function with one argument from a file under the current directory and emits a reviewable patch. Keep the signature, use functions without decorators or external dependencies, and review formatting changes from AST regeneration. It does not edit the checkout. Run your own integration tests before applying any patch. A passing example suite cannot establish general correctness. This prototype does not navigate whole repositories or solve arbitrary dependency-heavy projects.

## Model adapters

Set REASONLAB_CHAT_URL to your full HTTPS chat completions URL, REASONLAB_MODEL to your deployment name and REASONLAB_API_KEY in your environment. Requires bearer authentication and max_tokens support. No network by default. Enabling the model sends goal, examples, code and repair feedback to the configured endpoint. Do not send sensitive data. Use a disposable isolated machine for generated code. The worker limits time, memory, output and Linux syscalls, with no API credentials passed in its environment. This is experimental isolation, unsuitable for hostile programs. Traces can contain source and examples.

    python engine.py example.json --model --budget 3072
    python bench.py --live data --cli --model mai-code-2-flash --limit 10
    python paired.py data --cli --model mai-code-2-flash --out paired.jsonl

The first command can solve locally without calling the model. The latter two can incur charges. The paired harness compares the first generated Python program with the verified loop sharing that same initial call. It does not measure direct grid answers. It reserves up to 1024 output tokens per call for up to three requests per task, records provider-reported usage when available, and excludes input tokens from the budget. Check errors and usage before comparing rates. The Copilot CLI adapter uses non-interactive strict JSON output, records usage, and
does not enable tools. Replace data with a directory of labeled ARC-AGI-1 or
ARC-AGI-2 public evaluation JSONs to run a broader test. Evaluate each split
independently and freeze settings before scoring.

## Repository-scale agent

`universal.py` builds a lexical/symbol index, retrieves relevant files and verified
abstractions, asks the selected model for complete-file changes, validates them in a
temporary copy, retries with test feedback, and applies only a passing proposal when
`--apply` is supplied:

    python universal.py "add request tracing to the service" \
        --root . --model mai-code-2-flash --attempts 3 --apply

State is kept in `.reasonlab/index.json`, `.reasonlab/abstractions.json`,
`.reasonlab/search.json`, and `.reasonlab/usage/`. Candidate paths are constrained to
the repository, validation runs before application, and existing files are backed up
under `.reasonlab/backups/`.

## Measured pilot

coding.py includes 10 purpose-built small Python bugs with two examples and two additional checks each. Nine passed both additional checks without a model. Order-preserving deduplication remained unsolved. See coding.json. These tests exercise local mutations and provide no repository-scale benchmark.

The previous cold solver in plugin/ solved 1 of 10 public ARC-AGI-1 evaluation tasks. The chat assistant authored Python proposals from visible examples and test inputs using show.py before grading. Nine fit immediately. For be03b35f the initial constant 3 was replaced by the number of filled cells in the first quadrant after a demonstration failed. All ten final proposals passed all test grids. bench.py replays saved proposals from proposals/ and scores the complete test list exactly. See replay.json. No lookup by task ID occurs in the engine or live evaluation. Replaying prewritten task solutions measures reproducibility only. No live MAI score, autonomous accuracy or token savings established.

The sample was the first ten GitHub search matches for train under data/evaluation, not a random sample. It contains compact grids and may favor easier tasks. Public data may be familiar to a model. Normalized JSON from François Chollet, https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34/data/evaluation under Apache 2.0, see data/LICENSE. The engine is independent of the dataset. Only the optional baseline and benchmark scripts use its format.

A proposed research target is a gap of at most five percentage points on each benchmark
against an agreed frontier reference under matching conditions. Report full task counts,
first-program vs repaired accuracy, model usage, failed calls, latency and cost.
Repository-scale results must additionally report changed files, validation retries,
abstraction reuse, rollback count, and test-suite coverage. Public pilots cannot
establish semi-private leaderboard parity or Astra-level capability.
