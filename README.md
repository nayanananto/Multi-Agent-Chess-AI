# Multi-Agent Chess AI

An OpenAI-based chess project that combines specialist analysis, peer review,
and equal top-choice preference aggregation.

Five GPT-4o mini agents cover forcing moves, tactics, material, position, and
endgames. A sixth agent uses deterministic board features. The system proposes
legal moves, builds a candidate pool, collects initial rankings, exchanges peer
messages, and generates revised rankings before selecting one move.

## Method

```mermaid
flowchart LR
    A[Chess position] --> B[Legal moves and board facts]
    B --> C[Specialist proposals]
    C --> D[Shared candidate set]
    D --> E[Initial candidate ranking]
    E --> F[Peer review and revised ranking]
    F --> G[Preference aggregation]
    G --> H[Selected move]
    H --> I[Stockfish evaluation]
```

The role definitions and rubrics are fixed in code. Agents use prompt-based
specialization with the hosted model's existing weights.

Each agent contributes one top-choice preference. A move supported by at least
four of the six agents is selected. Otherwise, a ranking score selects a final
candidate pair, and each agent's relative ranking determines its preference.
Ranking scores include a small confidence adjustment.

The original field names `ballot`, `vote_counts`, and `consensus` remain in
JSON traces to preserve the saved experiment format.

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Language model | OpenAI GPT-4o mini |
| API integration | OpenAI Responses API through Python's `urllib.request` |
| Agent orchestration | Custom Python pipeline with `concurrent.futures.ThreadPoolExecutor` |
| Chess rules and board facts | `python-chess` |
| Structured output validation | Pydantic 2 and strict JSON Schema |
| Configuration | TOML and local `.env` credentials |
| Evaluation data | Lichess puzzle positions in JSONL |
| Move-quality evaluation | Stockfish 17.1 through the UCI protocol |
| Results and checkpoints | JSON traces and summaries |
| Report figures | Matplotlib |
| PDF export | Headless Google Chrome or Microsoft Edge |
| Testing | pytest with saved-response replay and mocked API calls |

## Setup

Python 3.10 or newer is required.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip install -e .
```

Copy `.env.example` to `.env` and fill `OPENAI_API_KEY`. Secrets and local
runtime outputs are ignored by Git. Commands below run from the project folder.

## Run the multi-agent method on 20 positions

```powershell
.venv/Scripts/python.exe -u -m chess_ai run-dataset --dataset data/positions_20.jsonl --config config/openai.toml --output-dir outputs/multi_agent_20 --resume
```

The command reuses completed traces when `--resume` is supplied. Each normal
position needs 15 API requests. Use a new output directory when changing the
model, prompts, or run settings.

## Run the single-agent baseline

```powershell
.venv/Scripts/python.exe -u scripts/run_single_agent_baseline.py --limit 20
```

The baseline receives the same model and legal board facts with one general
prompt. It returns one move in one request per position.
Its comparison uses the included matched multi-agent reference.

## Stockfish evaluation

Download [Stockfish](https://stockfishchess.org/download/) separately.
Set the executable path in `config/stockfish.toml`. The baseline requires
this configuration. The multi-agent run can be evaluated afterward.

```powershell
.venv/Scripts/python.exe -m chess_ai evaluate-run --run-dir outputs/multi_agent_20 --config config/stockfish.toml
```

Stockfish evaluates moves after selection. It supplies no move advice to agents.

## Recorded results on the same 20 positions

| Metric | Single agent | Multi-agent AI |
|---|---:|---:|
| Puzzle accuracy | 11/20 (55%) | 14/20 (70%) |
| Stockfish top-move match | 55% | 70% |
| Mean centipawn loss | 444.45 | 296.90 |
| Median centipawn loss | 1 | 0 |
| API requests | 20 | 300 |
| Mean agent runtime | 1.76 s | 14.30 s |
| Estimated API cost | $0.017 | $0.196 |

After peer messages, two wrong selected moves became correct and one correct
move became wrong. The multi-agent result moved from 13/20 to 14/20.

Both result summaries and all 40 traces are included under
`results/gpt4o_mini_20/`. These are development results from one run per method.
The complete workflows use different computation budgets. Repeated rankings
can also change model outputs, so this comparison does not isolate the effect
of communication.

## Report and diagrams

Open [the PDF report](reports/MultiAgentChessAI_Methodology_and_Results.pdf).
It includes the methodology diagram, results, and a real chessboard example.

Rebuild the report with the optional plotting dependency.

```powershell
.venv/Scripts/python.exe -m pip install -e ".[report]"
.venv/Scripts/python.exe scripts/build_final_project_report.py
.venv/Scripts/python.exe scripts/export_report_pdf.py
```

PDF export requires Google Chrome or Microsoft Edge. Use `--browser` with
the executable path if it is installed in a different location. The intermediate
HTML file is generated locally and excluded from Git.

## Verification

```powershell
.venv/Scripts/python.exe -m pytest -q
```

Tests use saved evidence or mocked providers and make no live API requests.

## Files

- `chess_ai/` contains the OpenAI provider, agents, facts, message routing,
  preference aggregation, and command-line interface.
- `config/` contains the evaluated method and Stockfish settings.
- `data/positions_20.jsonl` contains the 20 matched Lichess positions.
- `results/` contains the recorded evaluation and per-position traces.
- `scripts/` contains the single-agent runner and report builder.
- `reports/` contains the English report and its figures.

## Sources

Evaluation positions come from [Lichess puzzles](https://database.lichess.org/#puzzles).
See that page for dataset format and licensing.
Legal moves and board facts use [python-chess](https://python-chess.readthedocs.io/).
Move quality is evaluated with [Stockfish](https://stockfishchess.org/).
Model access uses the [OpenAI Responses API](https://developers.openai.com/api/docs/guides/structured-outputs).
