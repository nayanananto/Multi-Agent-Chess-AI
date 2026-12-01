"""Run one general chess agent and compare with saved council decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess
from pydantic import BaseModel, Field

from chess_ai.board import position_context
from chess_ai.config import load_config
from chess_ai.datasets import load_jsonl
from chess_ai.heuristics import grounded_move_facts
from chess_ai.providers import OpenAIProvider
from chess_ai.stockfish import evaluate_selected_move

PROMPT = (
    "You are a general chess analyst. Select the strongest legal move for the side to move. "
    "Consider checks and mating threats, tactical motifs, captures and exchanges, "
    "positional defense, and endgame play. Examine opponent replies before choosing. "
    "Use the supplied board facts as authoritative. State uncertainty when a longer "
    "continuation is unverified. Choose exactly one UCI move from the supplied legal moves "
    "and give a concise reason. Confidence is your subjective judgment."
)


class SingleMove(BaseModel):
    move_uci: str
    reason: str
    confidence: float = Field(ge=0, le=1)


def summarize(records):
    losses = [row["centipawn_loss"] for row in records]
    prompt = sum(row["prompt_tokens"] for row in records)
    cached = sum(row["cached_prompt_tokens"] for row in records)
    completion = sum(row["completion_tokens"] for row in records)
    return {
        "positions": len(records),
        "exact_move_accuracy": sum(row["exact_match"] for row in records)
        / len(records),
        "stockfish_best_move_match": sum(
            row["best_move"] == row["selected_move"] for row in records
        )
        / len(records),
        "mean_centipawn_loss": statistics.mean(losses),
        "median_centipawn_loss": statistics.median(losses),
        "within_100_cp": sum(loss <= 100 for loss in losses) / len(losses),
        "over_200_cp": sum(loss > 200 for loss in losses) / len(losses),
        "total_llm_requests": sum(row["llm_request_count"] for row in records),
        "total_prompt_tokens": prompt,
        "total_cached_prompt_tokens": cached,
        "total_completion_tokens": completion,
        "mean_agent_runtime_seconds": statistics.mean(
            row["runtime_seconds"] for row in records
        ),
        "estimated_cost_usd": (
            (prompt - cached) * 0.15 + cached * 0.075 + completion * 0.6
        )
        / 1e6,
    }


def run(args):
    config = load_config("config/openai.toml")
    engine = load_config("config/stockfish.toml").stockfish
    positions = load_jsonl("data/positions_20.jsonl")[: args.limit]
    reference = Path("results/gpt4o_mini_20/multi_agent/summary.json")
    council = json.loads(reference.read_text(encoding="utf-8"))
    council_by_id = {row["id"]: row for row in council["records"]}
    if len(positions) != args.limit or any(
        p.id not in council_by_id for p in positions
    ):
        raise ValueError(
            "Requested positions lack a matching saved multi-agent reference."
        )
    output = Path(f"outputs/local/openai_4o_mini_single_{args.limit}")
    traces = output / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    provider = OpenAIProvider(config.llm)
    records, paired = [], []
    for index, position in enumerate(positions, 1):
        path = traces / f"{index:04d}_{position.id}.json"
        board = chess.Board(position.fen)
        allowed = sorted(board.legal_moves, key=lambda move: move.uci())
        payload = {
            "position": position_context(board),
            "allowed_moves_with_deterministic_facts": [
                grounded_move_facts(board, move) for move in allowed
            ],
        }
        signature = hashlib.sha256(
            json.dumps(
                [PROMPT, config.llm.model_dump(), payload], sort_keys=True
            ).encode()
        ).hexdigest()
        if path.exists():
            trace = json.loads(path.read_text(encoding="utf-8"))
            if trace["signature"] != signature:
                raise ValueError(f"Saved baseline configuration differs: {path}")
        else:
            before = provider.metrics()
            started = time.perf_counter()
            answer = provider.generate(SingleMove, PROMPT, payload)
            move = chess.Move.from_uci(answer.move_uci)
            if move not in board.legal_moves:
                raise ValueError(f"Agent returned illegal move for {position.id}")
            after = provider.metrics()
            trace = {
                "signature": signature,
                "id": position.id,
                "fen": position.fen,
                "model": config.llm.model,
                "answer": answer.model_dump(),
                "runtime_seconds": time.perf_counter() - started,
                "provider_metrics": {key: after[key] - before[key] for key in after},
                "engine_evaluation": None,
            }
            path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
        move = chess.Move.from_uci(trace["answer"]["move_uci"])
        if (
            not trace["engine_evaluation"]
            or not trace["engine_evaluation"]["available"]
        ):
            evaluation = evaluate_selected_move(board, move, engine)
            if not evaluation.available:
                raise RuntimeError(evaluation.error)
            trace["engine_evaluation"] = evaluation.model_dump()
            path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
        usage = trace["provider_metrics"]
        row = {
            "id": position.id,
            "selected_move": move.uci(),
            "expected_move": position.expected_move_uci,
            "exact_match": move.uci() == position.expected_move_uci,
            "best_move": trace["engine_evaluation"]["best_move"],
            "centipawn_loss": trace["engine_evaluation"]["centipawn_loss"],
            "runtime_seconds": trace["runtime_seconds"],
            "prompt_tokens": usage["prompt_tokens"],
            "cached_prompt_tokens": usage["cached_prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "llm_request_count": usage["request_count"],
        }
        records.append(row)
        reference = council_by_id[position.id]
        assert reference["expected_move"] == position.expected_move_uci
        paired.append(reference)
        print(
            f"[{index}/{len(positions)}] {position.id}: {move.uci()} exact={row['exact_match']} cp_loss={row['centipawn_loss']}",
            flush=True,
        )
    result = {
        "model": config.llm.model,
        "method": "One general agent, one direct move-selection request per position",
        "prompt": PROMPT,
        "single_agent": summarize(records),
        "council_same_positions": summarize(paired),
        "paired_outcomes": {
            "both_correct": sum(
                a["exact_match"] and b["exact_match"] for a, b in zip(records, paired)
            ),
            "single_only_correct": sum(
                a["exact_match"] and not b["exact_match"]
                for a, b in zip(records, paired)
            ),
            "council_only_correct": sum(
                not a["exact_match"] and b["exact_match"]
                for a, b in zip(records, paired)
            ),
            "both_wrong": sum(
                not a["exact_match"] and not b["exact_match"]
                for a, b in zip(records, paired)
            ),
        },
        "records": records,
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "records"}, indent=2
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20, choices=range(1, 21))
    run(parser.parse_args())
