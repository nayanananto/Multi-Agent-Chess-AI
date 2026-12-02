"""Authoritative human-versus-specialists matches, with resumable chess history."""

from __future__ import annotations

import json
from pathlib import Path
from threading import RLock
from uuid import uuid4

import chess
import chess.pgn

from .demo_data import make_case
from .providers import OpenAIProviderError


class GameStore:
    def __init__(self, demo):
        self.demo = demo
        self.lock = RLock()
        self.games = {}
        self.directory = demo.output / "games"
        if self.directory.exists():
            for source in sorted(
                self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime
            )[-50:]:
                try:
                    game = json.loads(source.read_text(encoding="utf-8"))
                    board = chess.Board()
                    for row in game["history"]:
                        board.push_uci(row["uci"])
                    game["board"] = board
                    if game.get("busy"):
                        game["error"] = (
                            "The server restarted during analysis. Retry the AI turn."
                        )
                    game["busy"] = False
                    self.games[game["id"]] = game
                except (ValueError, KeyError, TypeError):
                    continue

    def _save(self, game):
        self.directory.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in game.items() if k != "board"}
        target = self.directory / (game["id"] + ".json")
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(data), encoding="utf-8")
        temporary.replace(target)

    def create(self, color):
        if not isinstance(color, str) or color not in {"white", "black"}:
            raise ValueError("Choose white or black.")
        with self.lock:
            if len(self.games) >= 50:
                raise ValueError(
                    "This server has reached 50 saved matches. Restart with a new output folder to start another collection."
                )
            game = dict(
                id=uuid4().hex,
                human_color=color,
                board=chess.Board(),
                history=[],
                version=0,
                busy=False,
                status="playing",
                result="*",
                termination=None,
                events=[],
                last_analysis=None,
                analyses={},
                error=None,
            )
            self.games[game["id"]] = game
            self._save(game)
            return self._snapshot(game)

    def _snapshot(self, game):
        board = game["board"]
        pgn = chess.pgn.Game.from_board(board)
        pgn.headers["White"] = (
            "Human" if game["human_color"] == "white" else "Multi-Agent Chess AI"
        )
        pgn.headers["Black"] = (
            "Human" if game["human_color"] == "black" else "Multi-Agent Chess AI"
        )
        pgn.headers["Result"] = game["result"]
        snapshot = {
            **{k: v for k, v in game.items() if k not in {"board", "analyses"}},
            "fen": board.fen(),
            "turn": "white" if board.turn else "black",
            "legal_moves": (
                [
                    {
                        "uci": m.uci(),
                        "san": board.san(m),
                        "from_square": chess.square_name(m.from_square),
                        "to_square": chess.square_name(m.to_square),
                        "promotion": (
                            chess.piece_name(m.promotion) if m.promotion else None
                        ),
                    }
                    for m in board.legal_moves
                ]
                if game["status"] == "playing"
                else []
            ),
            "in_check": board.is_check(),
            "can_claim_draw": game["status"] == "playing" and board.can_claim_draw(),
            "pgn": str(pgn),
        }
        return json.loads(json.dumps(snapshot))

    def get(self, game_id):
        with self.lock:
            if game_id not in self.games:
                raise KeyError("Match not found. Start a new match.")
            # Return a detached snapshot while workers may append events.
            return json.loads(json.dumps(self._snapshot(self.games[game_id])))

    def analysis(self, game_id, ply):
        with self.lock:
            return self.games[game_id].get("analyses", {})[str(ply)]

    def _active(self, game_id, version=None):
        if game_id not in self.games:
            raise KeyError("Match not found. Start a new match.")
        game = self.games[game_id]
        if game["status"] != "playing":
            raise ValueError("This match has finished.")
        if version is not None and (
            type(version) is not int or version != game["version"]
        ):
            raise ValueError("The board changed. Refresh the match before moving.")
        if game["busy"]:
            raise ValueError("The AI turn is running. Wait for it to finish.")
        return game

    def _push(self, game, move, actor):
        board = game["board"]
        san = board.san(move)
        board.push(move)
        game["history"].append(
            dict(
                ply=len(game["history"]) + 1,
                uci=move.uci(),
                san=san,
                actor=actor,
                fen=board.fen(),
            )
        )
        game["version"] += 1
        game["error"] = None
        outcome = board.outcome()
        if outcome:
            game.update(
                status="finished",
                result=outcome.result(),
                termination=outcome.termination.name.lower().replace("_", " "),
            )

    def move(self, game_id, move, version):
        with self.lock:
            game = self._active(game_id, version)
            board = game["board"]
            if ("white" if board.turn else "black") != game["human_color"]:
                raise ValueError("It is the AI's turn.")
            try:
                parsed = chess.Move.from_uci(move)
            except (ValueError, TypeError, AttributeError):
                raise ValueError("Select a legal move on the board.") from None
            if parsed not in board.legal_moves:
                raise ValueError("That move is not legal in the current position.")
            self._push(game, parsed, "human")
            self._save(game)
            return self._snapshot(game)

    def finish(self, game_id, action):
        with self.lock:
            game = self._active(game_id)
            human_turn = ("white" if game["board"].turn else "black") == game[
                "human_color"
            ]
            if action == "claim-draw":
                if not human_turn or not game["board"].can_claim_draw():
                    raise ValueError("A draw cannot be claimed on this turn.")
                result, reason = "1/2-1/2", "claimed draw"
            else:
                result, reason = (
                    "0-1" if game["human_color"] == "white" else "1-0"
                ), "human resigned"
            game.update(
                status="finished",
                result=result,
                termination=reason,
                version=game["version"] + 1,
            )
            self._save(game)
            return self._snapshot(game)

    def start_ai(self, game_id, version):
        if not self.demo.live:
            raise ValueError(
                "Start the local server with --live to enable AI gameplay."
            )
        with self.lock, self.demo.lock:
            game = self._active(game_id, version)
            board = game["board"]
            if ("white" if board.turn else "black") == game["human_color"]:
                raise ValueError("It is your turn.")
            if board.can_claim_draw():
                game.update(
                    status="finished",
                    result="1/2-1/2",
                    termination="AI claimed draw",
                    version=game["version"] + 1,
                )
                self._save(game)
                return self._snapshot(game)
            if any(j["status"] == "running" for j in self.demo.jobs.values()) or any(
                g["busy"] for g in self.games.values()
            ):
                raise ValueError(
                    "Another AI analysis is running. Retry when it finishes."
                )
            game.update(busy=True, error=None, events=[], last_analysis=None)
            fen = board.fen()
            self._save(game)
            self.demo.pool.submit(self._run_ai, game_id, version, fen)
            return self._snapshot(game)

    def _run_ai(self, game_id, version, fen):
        def emit(kind, payload=None, stage=None, detail=None):
            with self.lock:
                game = self.games[game_id]
                game["events"].append(
                    dict(
                        seq=len(game["events"]) + 1,
                        type=kind,
                        stage=stage or kind,
                        detail=detail or "",
                        payload=payload or {},
                    )
                )

        try:
            system = self.demo.system_factory(self.demo.config)
            trace = system.decide(
                fen,
                on_event=lambda s, d: emit("phase", stage=s, detail=d),
                on_activity=emit,
            )
            analysis = make_case(
                trace.model_dump(mode="json"), case_id="turn-" + str(version)
            )
            with self.lock:
                game = self.games[game_id]
                if (
                    game["version"] != version
                    or game["board"].fen() != fen
                    or game["status"] != "playing"
                ):
                    raise ValueError("The position changed before analysis completed.")
                move = chess.Move.from_uci(trace.selected_move_uci)
                if move not in game["board"].legal_moves:
                    raise ValueError("AI selected an illegal move.")
                game["last_analysis"] = analysis
                self._push(game, move, "ai")
                game.setdefault("analyses", {})[str(len(game["history"]))] = analysis
        except Exception as error:
            with self.lock:
                self.games[game_id]["error"] = (
                    str(error)
                    if isinstance(error, OpenAIProviderError)
                    else "AI analysis stopped. Your board is unchanged. Check the server configuration and retry."
                )
        finally:
            with self.lock:
                game = self.games[game_id]
                game["busy"] = False
                self._save(game)
