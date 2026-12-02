"""Build a portable demo from real saved traces and deterministic chess facts."""

from __future__ import annotations

import json
from pathlib import Path

import chess

from .specialties import specialty_registry_payload

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = Path(__file__).resolve().parent / "web"


def move_facts(board: chess.Board, move: chess.Move) -> dict:
    """Facts refer to the mover, with destination control measured after the move."""
    after = board.copy(stack=False)
    capture = board.is_capture(move)
    piece = board.piece_at(move.from_square)
    san = board.san(move)
    after.push(move)
    return {
        "uci": move.uci(),
        "san": san,
        "before_fen": board.fen(),
        "after_fen": after.fen(),
        "from_square": chess.square_name(move.from_square),
        "to_square": chess.square_name(move.to_square),
        "piece": chess.piece_name(piece.piece_type),
        "capture": capture,
        "check": after.is_check(),
        "mate": after.is_checkmate(),
        "promotion": chess.piece_name(move.promotion) if move.promotion else None,
        "attackers": len(after.attackers(after.turn, move.to_square)),
        "defenders": len(after.attackers(not after.turn, move.to_square)),
        "reply_count": after.legal_moves.count(),
    }


def board_payload(trace: dict) -> dict:
    board = chess.Board(trace["initial_fen"])
    pool = {p["move_uci"] for p in trace["proposals"]}
    moves = [
        move_facts(board, m) for m in sorted(board.legal_moves, key=lambda m: m.uci())
    ]
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn else "black",
        "in_check": board.is_check(),
        "legal_move_count": len(moves),
        "legal_moves": moves,
        "candidates": [m for m in moves if m["uci"] in pool],
    }


def make_case(
    trace: dict, *, case_id: str, position=None, record=None, baseline=None
) -> dict:
    position = position or {}
    expected = position.get("expected_move_uci")
    initial = trace["metadata"].get("initial_selected_move")
    final = trace["selected_move_uci"]
    if expected is None:
        outcome = "live"
    elif initial != expected and final == expected:
        outcome = "corrected"
    elif initial == expected and final != expected:
        outcome = "regressed"
    else:
        outcome = "unchanged_correct" if final == expected else "unchanged_wrong"
    return {
        "id": case_id,
        "rating": position.get("rating"),
        "themes": position.get("themes", []),
        "expected_move_uci": expected,
        "outcome": outcome,
        "record": record or {},
        "baseline": baseline,
        "trace": trace,
        "board": board_payload(trace),
    }


def build_demo_data(root: Path = PROJECT_ROOT) -> dict:
    multi = json.loads(
        (root / "results/gpt4o_mini_20/multi_agent/summary.json").read_text(
            encoding="utf-8"
        )
    )
    single = json.loads(
        (root / "results/gpt4o_mini_20/single_agent/summary.json").read_text(
            encoding="utf-8"
        )
    )
    positions = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in (root / "data/positions_20.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
    }
    baseline = {row["id"]: row for row in single["records"]}
    cases = []
    for record in multi["records"]:
        source = (root / record["trace"]).resolve()
        if not source.is_relative_to(root.resolve()):
            raise ValueError("Trace path must stay within the project.")
        trace = json.loads(source.read_text(encoding="utf-8"))
        cases.append(
            make_case(
                trace,
                case_id=record["id"],
                position=positions[record["id"]],
                record=record,
                baseline=baseline[record["id"]],
            )
        )
    corrected = sum(c["outcome"] == "corrected" for c in cases)
    regressed = sum(c["outcome"] == "regressed" for c in cases)
    correct = sum(
        c["trace"]["selected_move_uci"] == c["expected_move_uci"] for c in cases
    )
    return {
        "schema_version": 1,
        "roles": specialty_registry_payload()["agents"],
        "summary": {
            "positions": len(cases),
            "correct": correct,
            "initial_correct": correct - corrected + regressed,
            "baseline_correct": sum(bool(c["baseline"]["exact_match"]) for c in cases),
            "corrected": corrected,
            "regressed": regressed,
            "unchanged": len(cases) - corrected - regressed,
            "model": single["model"],
            "single_agent": single["single_agent"],
            "multi_agent": single["council_same_positions"],
            "paired_outcomes": single["paired_outcomes"],
        },
        "cases": cases,
    }


def write_demo_data(target: Path = WEB_ROOT / "demo-data.js") -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    # JS assignment, so recorded replay also works from a local file without fetch.
    encoded = json.dumps(build_demo_data(), ensure_ascii=True, separators=(",", ":"))
    target.write_text("window.CHESS_DEMO_DATA=" + encoded + ";\n", encoding="utf-8")
    return target
