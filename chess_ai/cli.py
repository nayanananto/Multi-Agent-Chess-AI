from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import chess
from .config import load_config
from .datasets import load_jsonl
from .orchestrator import ChessSystem
from .schemas import CouncilTrace
from .stockfish import evaluate_selected_move


def _slug(value: str) -> str:
    return "".join((character if character.isalnum() else "_" for character in value))[
        :80
    ]


def solve(args: argparse.Namespace) -> int:
    council = ChessSystem(load_config(args.config))
    trace = council.decide_and_save(args.fen, args.output)
    print(
        json.dumps(
            {
                "selected_uci": trace.selected_move_uci,
                "selected_san": trace.selected_move_san,
                "method": trace.consensus.method,
                "messages": len(trace.messages),
                "trace": str(Path(args.output).resolve()),
            },
            indent=2,
        )
    )
    return 0


def run_dataset(args: argparse.Namespace) -> int:
    council = ChessSystem(load_config(args.config))
    positions = load_jsonl(args.dataset)
    if args.limit is not None:
        positions = positions[: args.limit]
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for index, position in enumerate(positions, 1):
        trace_path = root / "traces" / f"{index:04d}_{_slug(position.id)}.json"
        resumed = getattr(args, "resume", False) and trace_path.is_file()
        if resumed:
            trace = CouncilTrace.model_validate_json(
                trace_path.read_text(encoding="utf-8")
            )
            if (
                trace.initial_fen != position.fen
                or trace.trace_version
                != CouncilTrace.model_fields["trace_version"].default
                or trace.provider != council.config.council.provider
                or (
                    council.provider
                    and trace.metadata.get("model") != council.config.llm.model
                )
            ):
                raise ValueError(f"Trace does not match this run: {trace_path}")
        else:
            trace = council.decide_and_save(position.fen, trace_path)
        exact = (
            trace.selected_move_uci == position.expected_move_uci
            if position.expected_move_uci
            else None
        )
        candidate_moves = {proposal.move_uci for proposal in trace.proposals}
        initial_top = {
            ballot.agent: min(ballot.entries, key=lambda entry: entry.rank).move_uci
            for ballot in trace.initial_ballots
        }
        final_top = {
            ballot.agent: min(ballot.entries, key=lambda entry: entry.rank).move_uci
            for ballot in trace.final_ballots
        }
        initial_expected_support = (
            sum((move == position.expected_move_uci for move in initial_top.values()))
            if position.expected_move_uci
            else None
        )
        final_expected_support = (
            sum((move == position.expected_move_uci for move in final_top.values()))
            if position.expected_move_uci
            else None
        )
        if initial_expected_support is None or final_expected_support is None:
            communication_label_effect = None
        elif final_expected_support > initial_expected_support:
            communication_label_effect = "helpful"
        elif final_expected_support < initial_expected_support:
            communication_label_effect = "harmful"
        else:
            communication_label_effect = "neutral"
        provider_metrics = trace.metadata.get("provider_metrics", {})
        records.append(
            {
                "id": position.id,
                "agent_architecture": trace.metadata.get("agent_architecture", "piece"),
                "selected_move": trace.selected_move_uci,
                "expected_move": position.expected_move_uci,
                "exact_match": exact,
                "expected_in_candidates": (
                    position.expected_move_uci in candidate_moves
                    if position.expected_move_uci
                    else None
                ),
                "consensus_method": trace.consensus.method,
                "message_count": len(trace.messages),
                "vote_change_count": trace.metadata.get("vote_change_count", 0),
                "agreement_delta": trace.metadata.get("agreement_delta", 0.0),
                "communication_label_effect": communication_label_effect,
                "debate_reasons": trace.metadata.get("debate_reasons", []),
                "initial_selected_move": trace.metadata.get("initial_selected_move"),
                "initial_expected_support": initial_expected_support,
                "final_expected_support": final_expected_support,
                "tactical_safety_count": trace.metadata.get("tactical_safety_count", 0),
                "proposal_fallback_count": trace.metadata.get(
                    "proposal_fallback_count", 0
                ),
                "ballot_repair_count": trace.metadata.get("ballot_repair_count", 0),
                "ballot_fallback_count": trace.metadata.get("ballot_fallback_count", 0),
                "runtime_seconds": trace.metadata.get("runtime_seconds", 0.0),
                "prompt_tokens": provider_metrics.get("prompt_tokens", 0),
                "cached_prompt_tokens": provider_metrics.get("cached_prompt_tokens", 0),
                "reasoning_tokens": provider_metrics.get("reasoning_tokens", 0),
                "completion_tokens": provider_metrics.get("completion_tokens", 0),
                "llm_request_count": provider_metrics.get("request_count", 0),
                "invalid_json_count": provider_metrics.get("invalid_json_count", 0),
                "adapter_switch_count": provider_metrics.get("adapter_switch_count", 0),
                "centipawn_loss": (
                    trace.engine_evaluation.centipawn_loss
                    if trace.engine_evaluation and trace.engine_evaluation.available
                    else None
                ),
                "trace": str(trace_path),
            }
        )
        suffix = " (resumed)" if resumed else ""
        print(
            f"[{index}/{len(positions)}] {position.id}: {trace.selected_move_uci}{suffix}"
        )
    labelled = [record for record in records if record["exact_match"] is not None]
    covered = [
        record for record in records if record["expected_in_candidates"] is not None
    ]
    losses = [
        record["centipawn_loss"]
        for record in records
        if record["centipawn_loss"] is not None
    ]
    effect_counts = Counter(
        (
            record["communication_label_effect"]
            for record in records
            if record["communication_label_effect"] is not None
        )
    )
    consensus_counts = Counter((record["consensus_method"] for record in records))
    summary = {
        "dataset": args.dataset,
        "agent_architecture": council.architecture,
        "model": council.config.llm.model if council.provider else None,
        "positions": len(records),
        "exact_move_accuracy": (
            sum((bool(record["exact_match"]) for record in labelled)) / len(labelled)
            if labelled
            else None
        ),
        "candidate_coverage": (
            sum((bool(record["expected_in_candidates"]) for record in covered))
            / len(covered)
            if covered
            else None
        ),
        "mean_centipawn_loss": sum(losses) / len(losses) if losses else None,
        "median_centipawn_loss": median(losses) if losses else None,
        "positions_with_debate": sum(
            (record["message_count"] > 0 for record in records)
        ),
        "positions_with_move_changes": sum(
            (
                record["initial_selected_move"] is not None
                and record["initial_selected_move"] != record["selected_move"]
                for record in records
            )
        ),
        "mean_messages": (
            sum((int(record["message_count"]) for record in records)) / len(records)
            if records
            else 0.0
        ),
        "mean_runtime_seconds": (
            sum((float(record["runtime_seconds"]) for record in records)) / len(records)
            if records
            else 0.0
        ),
        "total_prompt_tokens": sum(
            (int(record["prompt_tokens"]) for record in records)
        ),
        "total_cached_prompt_tokens": sum(
            (int(record["cached_prompt_tokens"]) for record in records)
        ),
        "total_reasoning_tokens": sum(
            (int(record["reasoning_tokens"]) for record in records)
        ),
        "total_completion_tokens": sum(
            (int(record["completion_tokens"]) for record in records)
        ),
        "total_llm_requests": sum(
            (int(record["llm_request_count"]) for record in records)
        ),
        "total_invalid_json": sum(
            (int(record["invalid_json_count"]) for record in records)
        ),
        "total_adapter_switches": sum(
            (int(record.get("adapter_switch_count", 0)) for record in records)
        ),
        "total_proposal_fallbacks": sum(
            (int(record["proposal_fallback_count"]) for record in records)
        ),
        "total_ballot_repairs": sum(
            (int(record["ballot_repair_count"]) for record in records)
        ),
        "total_ballot_fallbacks": sum(
            (int(record["ballot_fallback_count"]) for record in records)
        ),
        "positions_with_vote_changes": sum(
            (int(record["vote_change_count"]) > 0 for record in records)
        ),
        "communication_label_effects": dict(effect_counts),
        "consensus_methods": dict(consensus_counts),
        "records": records,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: value for (key, value) in summary.items() if key != "records"},
            indent=2,
        )
    )
    return 0


def evaluate_saved_run(args: argparse.Namespace) -> int:
    """Add Stockfish evaluations to existing traces without rerunning agents."""
    config = load_config(args.config)
    run_dir = Path(args.run_dir)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    evaluated = 0
    losses: list[int] = []
    records = summary.get("records", [])
    for index, record in enumerate(records, 1):
        recorded_path = Path(record["trace"])
        trace_path = (
            recorded_path
            if recorded_path.exists()
            else run_dir / "traces" / recorded_path.name
        )
        trace = CouncilTrace.model_validate_json(trace_path.read_text(encoding="utf-8"))
        board = chess.Board(trace.initial_fen)
        selected = chess.Move.from_uci(trace.selected_move_uci)
        evaluation = evaluate_selected_move(board, selected, config.stockfish)
        trace.engine_evaluation = evaluation
        trace_path.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
        record["selected_move"] = trace.selected_move_uci
        record["engine_available"] = evaluation.available
        record["best_move"] = evaluation.best_move
        record["centipawn_loss"] = evaluation.centipawn_loss
        record["engine_error"] = evaluation.error
        if evaluation.available:
            evaluated += 1
        if evaluation.centipawn_loss is not None:
            losses.append(evaluation.centipawn_loss)
        print(
            f"[{index}/{len(records)}] {record['id']}: cpl={evaluation.centipawn_loss} best={evaluation.best_move}"
        )
    summary["stockfish_evaluated_positions"] = evaluated
    summary["mean_centipawn_loss"] = sum(losses) / len(losses) if losses else None
    summary["median_centipawn_loss"] = median(losses) if losses else None
    summary["stockfish_best_move_match"] = (
        sum(
            (
                record.get("best_move") == record["selected_move"]
                for record in records
                if record.get("engine_available")
            )
        )
        / evaluated
        if evaluated
        else None
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "positions": len(records),
                "stockfish_evaluated_positions": evaluated,
                "mean_centipawn_loss": summary["mean_centipawn_loss"],
            },
            indent=2,
        )
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Chess AI")
    commands = parser.add_subparsers(dest="command", required=True)
    solve_command = commands.add_parser("solve")
    solve_command.add_argument("--fen", required=True)
    solve_command.add_argument("--config", default="config/openai.toml")
    solve_command.add_argument("--output", default="outputs/single_trace.json")
    solve_command.set_defaults(handler=solve)
    dataset = commands.add_parser("run-dataset")
    dataset.add_argument("--dataset", default="data/positions_20.jsonl")
    dataset.add_argument("--config", default="config/openai.toml")
    dataset.add_argument("--output-dir", default="outputs/multi_agent_20")
    dataset.add_argument("--limit", type=int)
    dataset.add_argument("--resume", action="store_true")
    dataset.set_defaults(handler=run_dataset)
    evaluation = commands.add_parser("evaluate-run")
    evaluation.add_argument("--run-dir", required=True)
    evaluation.add_argument("--config", default="config/stockfish.toml")
    evaluation.set_defaults(handler=evaluate_saved_run)
    args = parser.parse_args()
    return args.handler(args)
