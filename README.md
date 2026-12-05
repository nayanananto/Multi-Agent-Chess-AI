# Multi-Agent Chess AI

[![Human versus AI gameplay, with specialist proposals and changing preferences](docs/assets/gameplay-preview.gif)](docs/assets/gameplay-preview.mp4)

Three recorded human–AI exchanges, with agent activity beside the board.
[Watch the sharper MP4](docs/assets/gameplay-preview.mp4).

Multi-Agent Chess AI explores how several AI agents can work together to
choose a chess move. The main focus is **multi-agent orchestration and analysis
exchange**. The system assigns different chess responsibilities, coordinates
the agents, lets them review each other's ideas, and combines their preferences
into one move.

The agent roles are based on groups of chess ideas. For example, the tactics
agent looks for forks, pins, and discovered attacks. It studies moves that may
create these opportunities from the current board position. Other agents
consider mating threats, material gains, defense, and endgame progress.

The project runs locally in Python and uses OpenAI GPT-4o mini through API
calls. The experiment compares the multi-agent system with one general agent
on the same Lichess puzzle positions. Stockfish evaluates the chosen moves
after each method has made its decision.

## Method

The workflow starts from a position that could occur during a chess game.
Agents study the current board and suggest possible next moves.

1. **Prepare the board.** Python-chess provides legal moves and facts such as
   checks, captures, attackers, and defenders.
2. **Analyze from different roles.** Five GPT-4o mini agents suggest moves
   under their own chess objectives. A local rule-based verifier adds a
   deterministic view. Their proposals form one shared candidate set.
3. **Exchange and review ideas.** Agents rank the candidates and provide short
   reasons. Related agents' reviews become shared messages.
4. **Reconsider the choices.** Each agent reads these messages and ranks the
   same candidates again.
5. **Select one move.** The system combines the top-choice preferences using
   the same selection rule for all agents.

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

### How the specialist roles are defined

| Role | Chess ideas it examines |
|---|---|
| Forcing moves | Checks, forced replies, and mating threats |
| Tactics | Forks, pins, skewers, and discovered attacks |
| Material | Captures, exchanges, sacrifices, and possible material gains |
| Position and defense | Piece coordination, threats, and weaknesses |
| Endgame | Pawn promotion, king activity, and pawn races |
| Rule-based verifier | Legal board facts and fixed candidate scores |

A fork attacks multiple targets at once. A discovered attack happens when
moving one piece opens an attack by another. Agents examine whether candidate
moves can create advantages like these and what risks may follow.

Each LLM role is defined by its system prompt, objective, and checklist in
`chess_ai/specialties.py`. The prompts are linked to relevant Lichess chess
themes. All five roles use the same GPT-4o mini model.

### How orchestration connects the agents

The Python orchestrator runs each analysis phase, collects proposals, routes
peer reviews, and starts the next ranking phase. Short reasons and review
messages let agents consider ideas from other specialties before the move is
selected. Each stage is saved in a JSON trace so the process can be inspected.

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
| Interactive demo | HTML, CSS, JavaScript, SVG and a local Python HTTP server |

## Interactive demo

### Play a full match against the agents

Run `python -m chess_ai.demo --live` from your activated project environment,
then open **http://127.0.0.1:8765/play**. Keep `OPENAI_API_KEY` in the local
project `.env` or environment. Choose white or black, click a piece and a
highlighted destination, and watch the specialists respond.

The server validates every move using python-chess, including promotion,
castling, en passant, checkmate and draws. The AI uses our existing five
specialists plus a local verifier, peer reviews and preference aggregation.
The activity panel exposes phase progress, individual specialist completions,
proposals, reviews and the selection. It displays short model explanations,
not hidden model reasoning. Board computations are labelled separately.

Matches save automatically under `outputs/demo/games/` and resume after a
browser or server restart. PGN export and per-turn analysis archives are
available. Normal AI turns use 15 API requests, plus any retries. This is
relaxed turn-based play; no chess clock is imposed. Failed analysis preserves
the board and can be retried. Closing the browser does not cancel paid requests.

Recorded replay below remains free and works without a server. Gameplay
requires the live Python backend; the static replay ZIP alone cannot run it.

Explore the real experiment on a chessboard. Step through specialist proposals,
candidate rankings, peer messages and the selected move. Inspect agent roles,
preview candidate moves, and compare the results on all 20 saved positions.

**Without installing anything:** open [the demo](chess_ai/web/index.html) from
your downloaded project folder. It runs locally with recorded data and makes
no API requests. GitHub's file viewer does not execute the app.

**With a local server:** run this command from the project folder after setup:

```powershell
python -m chess_ai.demo
```

Open `http://127.0.0.1:8765`. To enable analysis of a new FEN position with
the existing GPT-4o mini workflow, keep your API key in `.env` and run:

```powershell
python -m chess_ai.demo --live
```

Live analysis uses paid API requests and saves its trace in `outputs/demo/`.
The demo shows actual phase progress while the workflow runs. Live mode is
restricted to localhost. Recorded playback remains available without a key.

To rebuild the portable demo ZIP for sharing or static hosting:

```powershell
python scripts/build_interactive_demo.py
```

See [DEMO.md](DEMO.md) for the controls, hosting instructions and verification.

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
