"""Create a self-contained technical report from the paired 20-case results."""

from __future__ import annotations

import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
BASE = ROOT / "results/gpt4o_mini_20/single_agent"
COUNCIL = ROOT / "results/gpt4o_mini_20/multi_agent"
COMPARE = json.loads((BASE / "summary.json").read_text(encoding="utf-8"))
ROWS = json.loads((COUNCIL / "summary.json").read_text(encoding="utf-8"))["records"][
    :20
]
SINGLE = {row["id"]: row for row in COMPARE["records"]}
NAVY, BLUE, GREEN, RED, GOLD = "#203345", "#326a9c", "#2f7864", "#b65649", "#bf9450"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def image(fig, name, alt):
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=180, bbox_inches="tight", facecolor="#fffdf8")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "figures" / f"{name}.png").write_bytes(stream.getvalue())
    plt.close(fig)
    return f'<img alt="{escape(alt)}" src="data:image/png;base64,{base64.b64encode(stream.getvalue()).decode()}">'


def box(ax, x, y, w, h, title, detail="", color=BLUE):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.07", ec=color, fc="#f2f6f6", lw=1.3
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.65 if detail else y + h / 2,
        title,
        ha="center",
        va="center",
        fontsize=11,
        weight="bold",
        color=color,
    )
    if detail:
        ax.text(
            x + w / 2,
            y + h * 0.25,
            detail,
            ha="center",
            va="center",
            fontsize=9.5,
            color=NAVY,
        )


def arrow(ax, start, end, color=BLUE):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4},
    )


def workflow():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set(xlim=(0, 12), ylim=(0, 5.2))
    ax.axis("off")
    # Two rows keep the complete flow readable within a short report figure.
    positions = [
        (0.3, 3.15),
        (3.3, 3.15),
        (6.3, 3.15),
        (9.3, 3.15),
        (9.3, 0.7),
        (6.3, 0.7),
        (3.3, 0.7),
        (0.3, 0.7),
    ]
    short_titles = [
        ("Chess position", "FEN input"),
        ("Legal moves\nand board facts", "python-chess"),
        ("Parallel specialist\nanalysis", "Role prompts and rules"),
        ("Shared\ncandidate set", "Merge and safety additions"),
        ("Initial candidate\nranking", "Evaluate legal candidates"),
        ("Peer review\nand revised ranking", "Review and rank again"),
        ("Preference\naggregation", "Equal agent contributions"),
        ("Selected move\nand evaluation", "Trace and Stockfish"),
    ]
    for (x, y), (title, detail) in zip(positions, short_titles):
        box(ax, x, y, 2.4, 1.25, title, detail)
    for index in range(3):
        x, y = positions[index]
        arrow(ax, (x + 2.5, y + 0.625), (x + 2.88, y + 0.625))
    arrow(ax, (10.5, 3.05), (10.5, 2.05))
    for index in range(4, 7):
        x, y = positions[index]
        arrow(ax, (x - 0.1, y + 0.625), (x - 0.48, y + 0.625))
    return image(
        fig,
        "workflow",
        "Multi-Agent Chess AI workflow from FEN input through specialist analysis, peer review, preference aggregation, and evaluation",
    )


def results_chart():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    labels = [
        [
            "Single\nagent",
            "Multi-agent before\nmessages",
            "Multi-agent after\nmessages",
        ],
        ["Wrong →\ncorrect", "Correct →\nwrong", "Same\nmove"],
    ]
    for ax, names, values, colors, title in zip(
        axes,
        labels,
        [[11, 13, 14], [2, 1, 17]],
        [[GOLD, BLUE, GREEN], [GREEN, RED, "#9aa7af"]],
        ["Correct answers on the same 20 boards", "Multi-agent changes after messages"],
    ):
        ax.bar(names, values, color=colors, width=0.6)
        ax.set(ylim=(0, 20), yticks=[0, 5, 10, 15, 20])
        ax.set_title(title, fontsize=12, weight="bold", color=NAVY, pad=16)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.13)
        for i, value in enumerate(values):
            ax.text(i, value + 0.5, str(value), ha="center")
    axes[0].set_ylabel("Correct selections")
    axes[1].set_ylabel("Positions")
    fig.tight_layout(w_pad=3)
    return image(
        fig,
        "results",
        "Accuracy and final decision changes for the 20 paired positions",
    )


def case_study():
    row = next(row for row in ROWS if row["id"] == "000Vc")
    trace = json.loads((ROOT / row["trace"]).read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(11, 5.5))
    ax = fig.add_axes([0.04, 0.12, 0.44, 0.81])
    squares = {}
    glyphs = dict(zip("KQRBNPkqrbnp", "♔♕♖♗♘♙♚♛♜♝♞♟"))
    for rank_index, row_fen in enumerate(trace["initial_fen"].split()[0].split("/")):
        file_index = 0
        for char in row_fen:
            if char.isdigit():
                file_index += int(char)
            else:
                squares[(file_index, 7 - rank_index)] = char
                file_index += 1
    for x in range(8):
        for y in range(8):
            color = "#e8dfc9" if (x + y) % 2 else "#72917e"
            if (x, y) in {(6, 5), (7, 4)}:
                color = "#e4bd63"
            ax.add_patch(Rectangle((x, y), 1, 1, fc=color))
            if (x, y) in squares:
                ax.text(
                    x + 0.5,
                    y + 0.5,
                    glyphs[squares[(x, y)]],
                    ha="center",
                    va="center",
                    fontsize=33,
                    color="#17272d",
                )
    arrow(ax, (6.5, 5.5), (7.5, 4.5), "#17272d")
    ax.set(
        xlim=(0, 8),
        ylim=(0, 8),
        aspect="equal",
        xticks=[x + 0.5 for x in range(8)],
        xticklabels=list("abcdefgh"),
        yticks=[y + 0.5 for y in range(8)],
        yticklabels=list("12345678"),
    )
    ax.tick_params(length=0)
    ax.set_title("Puzzle 000Vc • Black to move", color=NAVY, fontsize=12, pad=10)
    fig.text(
        0.55,
        0.80,
        "A small move, a changed decision",
        fontsize=17,
        weight="bold",
        color=NAVY,
    )
    fig.text(
        0.55,
        0.62,
        "Before messages    g6–g5\n\nAfter messages       g6×h5",
        fontsize=14,
        linespacing=1.7,
        color=NAVY,
    )
    fig.text(
        0.55,
        0.36,
        "The final move matches the Lichess answer.\nThe pawn on g6 captures the pawn on h5.\n\nThis is one of the two wrong-to-correct changes.",
        fontsize=11,
        linespacing=1.65,
        color=NAVY,
    )
    return image(
        fig,
        "case_000Vc",
        "Actual puzzle 000Vc with the final black pawn capture g6h5 highlighted",
    )


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{escape(x)}</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join(f"<td>{escape(str(value))}</td>" for value in row)
            + "</tr>"
            for row in rows
        )
        + "</tbody></table>"
    )


def build():
    assert len(ROWS) == len(SINGLE) == 20
    assert [row["id"] for row in ROWS] == list(SINGLE)
    assert sum(row["exact_match"] for row in ROWS) == 14
    assert sum(row["exact_match"] for row in SINGLE.values()) == 11
    changes = [
        row for row in ROWS if row["selected_move"] != row["initial_selected_move"]
    ]
    assert len(changes) == 3 and sum(row["exact_match"] for row in changes) == 2
    assert (
        sum(row["initial_selected_move"] == row["expected_move"] for row in ROWS) == 13
    )
    single, council = COMPARE["single_agent"], COMPARE["council_same_positions"]
    metrics = table(
        ["Metric", "Single agent", "Council"],
        [
            ["Puzzle accuracy", "11/20 (55%)", "14/20 (70%)"],
            ["Stockfish top-move match", "11/20 (55%)", "14/20 (70%)"],
            ["Mean / median loss (cp)", "444.45 / 1", "296.90 / 0"],
            ["Moves losing over 200 cp", "9/20", "6/20"],
            ["API requests", "20", "300"],
            ["Input / output tokens", "107,020 / 1,101", "1,107,435 / 50,736"],
            ["Mean agent time per position", "1.76 seconds", "14.30 seconds"],
            [
                "Estimated API cost",
                f"USD {single['estimated_cost_usd']:.3f}",
                f"USD {council['estimated_cost_usd']:.3f}",
            ],
        ],
    )
    appendix = table(
        ["ID", "Expected", "Single", "Loss", "Council before", "Council after", "Loss"],
        [
            [
                row["id"],
                row["expected_move"],
                SINGLE[row["id"]]["selected_move"],
                SINGLE[row["id"]]["centipawn_loss"],
                row["initial_selected_move"],
                row["selected_move"],
                row["centipawn_loss"],
            ]
            for row in ROWS
        ],
    )
    changed_table = table(
        ["Puzzle", "Before → after", "Observed change"],
        [
            [
                row["id"],
                row["initial_selected_move"] + " → " + row["selected_move"],
                "Wrong → correct" if row["exact_match"] else "Correct → wrong",
            ]
            for row in changes
        ],
    )
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chess Council — Methodology and Results</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#e8e8e1;color:#243441;font:16px/1.65 Georgia,serif}}
main{{max-width:1100px;margin:28px auto;background:#fffdf8;padding:48px 60px}}
h1,h2,h3,.eyebrow,th,figcaption,.lead,summary{{font-family:Arial,sans-serif}}
h1{{font-size:48px;line-height:1.05;letter-spacing:-1.5px;margin:15px 0;color:#203345}}
h2{{font-size:25px;color:#255c70;margin:34px 0 12px}}h3{{font-size:18px;margin:20px 0 8px}}
p{{margin:8px 0 16px}}.eyebrow{{font-size:12px;text-transform:uppercase;letter-spacing:1.8px;color:#556b72}}
.lead{{font-size:19px;line-height:1.6;max-width:830px}}.pieces{{font-size:44px;letter-spacing:10px;color:#8c703d}}
.note{{padding:16px 20px;background:#edf3ef;border-left:4px solid #2f7864}}
.small{{font-size:14px;color:#53656c}}figure{{margin:22px 0;break-inside:avoid}}
img{{width:100%;display:block}}figcaption{{font-size:13px;line-height:1.5;color:#53656c;margin-top:8px}}
table{{width:100%;border-collapse:collapse;font:14px/1.5 Arial,sans-serif;margin:20px 0}}
th,td{{text-align:left;padding:10px 12px;border-bottom:1px solid #d9dfda;vertical-align:top}}
th{{color:#255c70;background:#eff2eb}}code{{font:13px Consolas,monospace;overflow-wrap:anywhere}}
pre{{background:#eef1ef;padding:16px;white-space:pre-wrap;font:13px/1.7 Consolas,monospace}}
a{{color:#255c70}}summary{{cursor:pointer;color:#255c70;font-weight:bold;padding:12px 0}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:25px}}
@media(max-width:720px){{main{{padding:25px 18px;margin:0}}h1{{font-size:36px}}.two{{display:block}}table{{font-size:11px}}td,th{{padding:7px}}}}
@media print{{@page{{size:A4;margin:14mm}}body{{background:white;font-size:10.5pt;line-height:1.5}}main{{margin:0;padding:0}}h1{{font-size:30pt}}h2{{font-size:16pt;margin:24px 0 10px;break-after:avoid}}h3{{break-after:avoid}}p{{margin:6px 0 10px}}figure{{margin:14px 0}}figure,tr,table{{break-inside:avoid}}table{{font-size:9pt}}.lead{{font-size:16px}}.pieces{{font-size:26pt}}}}
</style></head><body><main>
<div class="eyebrow">Project report · 20 paired chess positions · 1 December 2026</div>
<div class="pieces" aria-label="Chess pieces">♔ ♕ ♗ ♘ ♖ ♙</div>
<h1>Inside the Chess Council</h1>
<p class="lead">Agents study a chess position, exchange their analysis, and work toward one move.</p>
<p>Multi-Agent Chess AI explores how several AI agents can work together to choose a chess move.
Its main focus is <strong>multi-agent orchestration and analysis exchange</strong>.
A local Python program coordinates agents that use OpenAI GPT-4o mini through API calls.
The experiment compares this system with a single general agent on the same Lichess puzzle
positions. Stockfish evaluates the moves after each method has made its decision.</p>
<p>Agent roles are based on groups of chess ideas. For example, the tactics agent studies
forks, pins, and discovered attacks. It examines moves that may create these advantages
from the current position. Other agents examine mating threats, material gains,
defense, and endgame progress. They share short reasons and reviews before the system
combines their preferences into a selected move.</p>

<h2>1. Follow a position through the system</h2>
<p>The workflow starts from a position that could occur during a chess game.
The python-chess library lists legal moves and calculates board facts.
Specialist agents suggest moves under their own chess objectives.
The system collects their proposals, shares peer reviews, and asks agents to reconsider
their candidate rankings. A common selection rule then combines their top choices.
The orchestrator controls this flow and records each stage.</p>
<figure>{workflow()}<figcaption>Figure 1. The Chess Council workflow.
Each council phase finishes before the next begins. The five model calls within a phase
can run concurrently. The verifier uses local rules. Stockfish scores the selected moves afterward.</figcaption></figure>
<h3>What does each agent see?</h3>
<p>A role prompt defines the agent's objective and rubric. Its user payload contains the board,
legal UCI moves, and computed facts. Facts include captures, checks, immediate mate, promotion,
destination attackers and defenders, phase, and opponent replies. The proposal output contains
a move, a short reason, and confidence. Each functional role may suggest a move by any piece.</p>
<p>Proposals are merged and duplicates are removed. A fixed routine tries the remaining
legal moves on a board copy and identifies checks, captures, promotions, and immediate mates.
It may add up to three of these moves, with all immediate mates retained.
This rule helps include tactical candidates. It does not establish that every added move is strong.
Every agent then ranks every candidate.
The initial ranking stage can already read the shared proposal reasons.</p>
<pre>Proposal   move_uci · move_san · rationale · confidence
Ranking    move_uci · rank · utility · confidence · verdict · reason
Message    sender · recipient · candidate_move · stance · reason · confidence · relation</pre>

<h2>2. Specialist roles</h2>
{table(["Role", "Question it studies"], [
    ["Forcing and mate", "Does this move create a check, forced reply, or mating threat?"],
    ["Tactics", "Can a move create a fork, pin, skewer, discovered attack, or short combination?"],
    ["Material", "What is gained or lost after captures and exchanges?"],
    ["Position and defense", "Does the move improve coordination or leave a weakness?"],
    ["Endgame and promotion", "How does it affect king activity, pawn races, and conversion?"],
    ["Deterministic verifier", "How do the candidates score under the fixed board-feature rules?"],
])}
<p>A fork attacks multiple targets at once. A discovered attack occurs when moving one
piece opens an attack by another. The agents study whether a move can create opportunities
like these, while also considering possible risks.</p>
<p>Each LLM specialist has a different role prompt, objective, and checklist.
These definitions are stored in code and linked to relevant Lichess chess themes.
The five specialists use the same GPT-4o mini model.
The verifier uses local board-feature rules. Each agent may examine moves by any chess piece.</p>

<h2>3. How a disagreement becomes one move</h2>
<p>A fixed graph connects related roles, such as forcing–tactics, tactics–material,
material–endgame, and each role's relevant verification links.
A reviewer's existing candidate evaluation becomes a message to a proposal owner.
The code permits at most two messages per sender. This step needs no additional model call.
Every agent receives the shared messages and returns a revised candidate ranking.</p>
<p>Each agent contributes one top-choice preference. A candidate supported by at least four
of the six agents becomes the selected move. If this threshold is not reached, the system
keeps the two candidates with the highest total ranking scores.
Each agent's ranking then determines which of these two candidates it prefers.
The candidate with more agent preferences is selected.
The scoring and tie-breaking rules are public code.</p>
<pre>Ranking points = (candidate count − candidate rank) × (0.75 + 0.25 × confidence)</pre>
<p>Each agent contributes equally to the top-choice preference count.
The ranking score uses the confidence adjustment shown above to select the final candidate pair
and resolve ties. A remaining score tie uses a fixed UCI order.
Confidence is an agent's subjective score, so it should be read as an opinion.</p>

<h2>4. Prompt specialization and the evaluated configuration</h2>
<p>The experiment uses GPT-4o mini as a hosted model. Five specialist system prompts
are assembled from the fixed role registry. Each prompt includes the role's objective,
reviewed rubric, and relevant chess themes. For example, the material prompt asks the
agent to consider captures and likely recaptures. The tactics prompt asks it to examine
motifs such as forks, pins, skewers, and discovered attacks.</p>
<p>The same role instructions are used when proposing moves and ranking candidates.
The stage-specific user payload supplies the current board facts, candidate moves,
proposal reasons, and available messages. This creates prompt-based specialization
at inference time. The experiment uses the hosted model's existing weights.</p>
{table(["Setting", "Value used in this experiment"], [
    ["Model / API", "gpt-4o-mini / OpenAI Responses API"],
    ["Agent roles", "Five LLM specialists and one deterministic verifier"],
    ["Model specialization", "Role prompts, objectives, and rubrics"],
    ["Output format", "Strict JSON schema with legality and ranking-coverage checks"],
    ["Output limit / reasoning setting", "4096 tokens / no reasoning-effort parameter sent"],
    ["Concurrency / API retries", "Up to five workers / up to two retries"],
    ["Candidate proposals", "One per role, plus tactical safety candidates"],
    ["Communication", "One round per position, at most two messages per sender"],
    ["Selection", "Equal top-choice preferences, a four-agent threshold, then pairwise ranking"],
])}
<p>The baseline uses one general prompt covering the same chess concerns.
It sees all legal moves with board facts and returns one move in a single request.
The council instead distributes these concerns across its five role prompts and local verifier.</p>

<h2>5. The 20-position experiment</h2>
<p>Both methods are evaluated on the same 20 Lichess puzzle positions.
The single-agent method selects one move using a general chess prompt and board facts.
The multi-agent method uses specialist proposals, shared messages, and preference aggregation.
Each selected move is compared with the expected puzzle answer and evaluated by Stockfish.</p>
<p>The converter applies the puzzle's setup move to the original board.
The following move becomes the expected answer and is kept out of the agent's decision payload.</p>
<p>Both methods use GPT-4o mini with a 4096-token output limit.
The baseline uses one API call per board. The council uses five proposal calls,
five initial-ranking calls, and five revised-ranking calls.
The deterministic verifier runs locally. Stockfish 17.1 then evaluates both methods at depth 14,
with one thread and a 128 MB hash setting.</p>
<p>Exact accuracy counts a match with the expected Lichess move.
Centipawn loss measures how much engine evaluation falls after the chosen move.
Roughly 100 cp equals one pawn of evaluation. Smaller losses are better.
The engine's own top-move match is also recorded.</p>
{metrics}
<figure>{results_chart()}<figcaption>Figure 2. The council solved three more puzzles than the
single agent. Its explicit message round contributed a net increase of one correct selection.</figcaption></figure>
<p>The two methods both solved eight positions. The council alone solved six,
the single agent alone solved three, and both missed three.
The council contained the expected move in 18 candidate sets.
Four available target moves were lost during final selection, and two targets were missing from the pool.</p>
<p>The 15-percentage-point accuracy gain came with about
{council['estimated_cost_usd']/single['estimated_cost_usd']:.1f} times the estimated API cost.
Runtime values measure agent processing and exclude later Stockfish scoring.
Cost estimates use recorded input, cached-input, and output tokens at the documented GPT-4o mini rates.
Cached input is part of the input-token total.</p>

<h2>6. Three decisions changed after messages</h2>
<p>At least one agent changed its top-choice preference in 10 positions.
Only three positions changed the final selected move.
Two wrong answers became correct, while one correct answer became wrong.
The council moved from <strong>13/20 before messages to 14/20 afterward</strong>.
The other 17 boards kept the same final choice.</p>
{changed_table}
<figure>{case_study()}<figcaption>Figure 3. An actual corrected decision from the saved traces.
The arrow shows Black's final pawn capture on h5.
The observed change follows the message round, but the trace alone cannot establish which message caused it.</figcaption></figure>
<p>In this trace, the verifier opposed <code>g6g5</code> because its destination had more
attackers than defenders. Another role initially supported the same move.
The example shows how agents can hold competing preferences before final selection.</p>
<p>A model may choose a different move when it is asked to evaluate the same position again.
To understand how much peer messages help, a further test could repeat the ranking
with and without these messages. Comparing the two results would help us see whether
the messages lead to better choices.</p>

<h2>7. What the result supports</h2>
<p>The project provides a working, inspectable method for combining specialist views.
The council achieved higher accuracy and lower mean loss on this sample.
The workflow combines specialist analysis, a shared candidate pool, a rule-based verifier,
peer communication, and repeated evaluation. These components work together to support
move selection. The reported results measure the performance of this complete workflow.</p>
<p>The evaluation includes one run per method on 20 development positions.
It supports a project demonstration, while wider claims require repeated tests on new positions.
Agents sharing one base model can repeat the same mistakes.
Role prompts provide specialization signals,
but do not guarantee expert reasoning.
Exact matching may also reject a different strong move. Stockfish scores add context,
although depth and mate-score conversion affect those scores.</p>

<details><summary>Technical appendix — all 20 paired decisions</summary>
<p>Moves use UCI coordinates. Loss values are in centipawns.
The multi-agent columns show the selected move before and after the message round.</p>{appendix}</details>
<details><summary>Implementation and evidence</summary>
<p>The baseline results are stored in
<code>results/gpt4o_mini_20/single_agent/summary.json</code>.
The matched multi-agent records are stored in
<code>results/gpt4o_mini_20/multi_agent/summary.json</code>.
Every decision has a JSON trace. The evaluated council configuration is
<code>config/openai.toml</code>.</p>
<p><code>orchestrator.py</code> schedules phases with a thread pool.
<code>agents.py</code> defines role behavior and validates candidate-ranking coverage.
<code>providers.py</code> calls the Responses API with a strict JSON schema, tracks usage,
and retries temporary failures. <code>communication.py</code> assembles reviews.
<code>consensus.py</code> applies preference aggregation. <code>specialties.py</code> stores the role
objectives and rubrics. <code>scripts/run_single_agent_baseline.py</code> runs the baseline.</p>
<p>The baseline and council samples recorded zero invalid JSON outputs.
Legality checks constrain moves, while board facts support the prompts.
The verifier's heuristic score has a narrower scope than full proof of every model claim.</p>
<p>Project sources are
<a href="https://database.lichess.org/#puzzles">Lichess puzzles</a>,
<a href="https://python-chess.readthedocs.io/">python-chess</a>,
<a href="https://github.com/official-stockfish/Stockfish/releases/tag/sf_17.1">Stockfish 17.1</a>,
and <a href="https://developers.openai.com/api/docs/models/gpt-4o-mini">GPT-4o mini documentation and pricing</a>.
Pricing was checked on 1 December 2026. Configuration details are sourced from the evaluated local files.</p>
</details></main></body></html>"""
    OUT.mkdir(exist_ok=True)
    report = report.replace("Inside the Chess Council", "Multi-Agent Chess AI")
    report = report.replace("Chess Council", "Multi-Agent Chess AI")
    report = report.replace("Council", "Multi-agent AI").replace(
        "council", "multi-agent system"
    )
    target = OUT / "MultiAgentChessAI_Methodology_and_Results.html"
    target.write_text(report, encoding="utf-8")
    print(target)
    print(
        "Verified 20 paired positions, 11 vs 14 correct, 2 corrections and 1 regression."
    )


if __name__ == "__main__":
    build()
