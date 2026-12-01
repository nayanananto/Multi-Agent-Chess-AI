"""Optional Stockfish referee. It never participates in council selection."""

from __future__ import annotations

from pathlib import Path

import chess
import chess.engine

from .config import StockfishSettings
from .schemas import EngineEvaluation


def evaluate_selected_move(
    board: chess.Board,
    selected_move: chess.Move,
    settings: StockfishSettings,
) -> EngineEvaluation:
    if not settings.enabled:
        return EngineEvaluation(available=False, error="Stockfish evaluation disabled")
    binary = Path(settings.binary)
    if not settings.binary or not binary.exists():
        return EngineEvaluation(
            available=False, error=f"Stockfish binary not found: {binary}"
        )
    color = board.turn
    engine = chess.engine.SimpleEngine.popen_uci(str(binary))
    try:
        engine.configure({"Hash": settings.hash_mb, "Threads": settings.threads})
        limit = chess.engine.Limit(depth=settings.depth)
        best_info = engine.analyse(board, limit)
        best_move = best_info.get("pv", [None])[0]
        best_score = best_info["score"].pov(color).score(mate_score=100_000)

        after = board.copy(stack=False)
        after.push(selected_move)
        if after.is_game_over():
            outcome = after.outcome()
            if outcome and outcome.winner == color:
                selected_score = 100_000
            elif outcome and outcome.winner is None:
                selected_score = 0
            else:
                selected_score = -100_000
        else:
            selected_info = engine.analyse(after, limit)
            selected_score = selected_info["score"].pov(color).score(mate_score=100_000)
        loss = None
        if best_score is not None and selected_score is not None:
            loss = max(0, best_score - selected_score)
        return EngineEvaluation(
            available=True,
            best_move=best_move.uci() if best_move else None,
            best_score_cp=best_score,
            selected_score_cp=selected_score,
            centipawn_loss=loss,
            depth=settings.depth,
        )
    except Exception as exc:
        return EngineEvaluation(available=False, error=str(exc), depth=settings.depth)
    finally:
        engine.quit()
