# Interactive demo

## Human versus multi-agent gameplay

Start `python -m chess_ai.demo --live` and open `/play` on the local demo
server. Choose your color. White moves first, so choosing black starts an AI
opening turn. Select your piece and a highlighted square; choose a piece type
when promoting a pawn. Server-side chess rules decide which moves are legal.

During an AI turn, the activity panel shows actual phase events and specialist
completions. Proposals, initial rankings, peer messages and revised rankings
are published as those outputs become available. The board changes only after
the chosen move is validated. These are public model explanations and local
computations; the application does not expose private chain-of-thought or
invent tool calls. The engine is not used to choose the agents' move.

The match records SAN/UCI move history and can be exported as PGN. Browsing
history is read-only. Checkmate, stalemate, insufficient material, fivefold
repetition and the seventy-five-move rule finish the game automatically.
The human can claim an eligible repetition/fifty-move draw on their turn;
the AI claims an eligible draw before starting another paid analysis.
Resignation and draw claims wait until the active AI turn finishes.

The browser remembers the match identifier. The server checkpoints every move
and completed AI analysis in `outputs/demo/games/`. Resume requires the same
server output folder. An interrupted AI turn is marked for retry rather than
silently replayed. Each AI turn's trace is archived and available through
`GET /api/games/{id}/analysis/{ply}`. Up to 50 matches are retained per output
folder. The API uses board versions to reject stale or duplicate moves.

Gameplay requires the local backend with live mode enabled and a valid key.
The static site only provides recorded exploration. No live model run is
required by the automated tests; synthetic outputs exercise the real pipeline.

The demo makes the multi-agent workflow inspectable. It uses all 20 positions
from the reported GPT-4o mini experiment, including successful choices, missed
moves, and decisions that changed after peer messages.

## Open it

For recorded replay, open `chess_ai/web/index.html` directly. Keep the adjacent
CSS and JavaScript files in the same folder. No Python, key or internet
connection is needed. Alternatively run `python -m chess_ai.demo` and open
`http://127.0.0.1:8765`.

## Explore the process

- Select a position and step through its workflow, or play the stages.
- Inspect proposals and preview candidates on the board. Flip the board to
  view the other side. Move previews are calculated by python-chess.
- Select a specialist to inspect its objective and its short recorded reasons.
- Inspect the role interaction graph and the sender, recipient and content
  of peer messages. The graph displays actual configured relationships.
- Compare initial and revised rankings, and see each agent's top choice.
- Inspect the selected move and the stored Stockfish evaluation.
- Explore the results view for the matched single-agent comparison.

## What the display means

Recorded playback reveals saved stage outputs. Its animation speed is for
presentation; the original trace does not contain individual agent start/end
times. Parallel phases reflect the code's execution model, not a reconstruction
of individual call timings.

The text is the agents' recorded public explanation, not a transcript of private
model reasoning. These explanations can contain mistakes. The board facts
come from python-chess, while the specialists' assessments come from the model.
Confidence is subjective and is not a calibrated chance of correctness.

Peer messages reuse reviews from the initial ranking stage. Messages are routed
through the configured role graph and made available to all specialists for
the revised ranking. They do not require another set of message-generation
model calls. The verifier uses local rules rather than an LLM.

The expected puzzle move and stored engine evaluation are comparison evidence.
They are not supplied as answers to the agents. Stockfish runs after selection;
the demo replays those saved scores. A new live position has no puzzle answer,
and engine scores are only available if Stockfish is configured.

The before/after result is an observed change, not proof that a particular
message caused it. The comparison includes one run per method on 20 development
positions, with different computation budgets. The saved experiment is not
recomputed when a filter or playback control changes.

## Live analysis

1. Install the project as described in the README and activate your environment.
2. Put `OPENAI_API_KEY` in the project `.env` file or environment.
3. Run `python -m chess_ai.demo --live` from the project folder.
4. Open the live mode, enter a complete FEN, and start analysis.

Live analysis executes the same `ChessSystem` used by the recorded experiment.
The configuration is `config/openai.toml`: five GPT-4o mini specialists, a local
verifier, one shared message round, and equal top-choice preferences. A normal
position uses 15 model requests. Failed requests can add retries and API cost.
There is one active position at a time. Closing the browser does not cancel an
already running model request.

The key stays on the Python server. It is never sent to the browser or included
in the exported replay. Live mode binds to localhost; do not use this development
server as a public paid-API service. For public sharing, use the static replay.
Completed live traces are saved under `outputs/demo/`; restarting the server
clears the in-memory job list but keeps these files.

## Share or host the recorded demo

Run `python scripts/build_interactive_demo.py`. The archive is created at
`outputs/Multi-Agent-Chess-AI-Interactive-Demo.zip`. Extract it and open
`index.html`, or host its files together on a static website.

For Hugging Face Spaces, create a **Static HTML** Space and upload `index.html`,
`app.js`, `styles.css`, and `demo-data.js` from the archive. Set the application
file to `index.html`. Include the report or repository link in the Space's
description. The replay needs no API secret and starts no paid model calls.
No files are automatically uploaded by this project.

## Verify

Run `python -m pytest -q`. Tests reproduce all 20 decisions from recorded model
outputs, check the demo's totals against the report, verify special-move board
previews, and exercise local live-job progress and error handling with recorded
responses. Tests make no paid API calls.

Rebuild demo data after changing saved experiment files:

```sh
python scripts/build_interactive_demo.py
```

Static assets live in `chess_ai/web/`. `chess_ai/demo_data.py` builds the replay
bundle; `chess_ai/demo.py` serves it and manages optional live analysis.
