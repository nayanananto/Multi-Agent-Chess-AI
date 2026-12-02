from threading import Event
import chess
import pytest

from chess_ai.demo import DemoState
from chess_ai.orchestrator import ChessSystem
from chess_ai.schemas import ProposalBatch


class LegalProvider:
    """Exercise all real specialists with synthetic structured outputs, no network."""

    def __init__(self):
        self.calls = 0

    def metrics(self):
        return {"request_count": self.calls}

    def generate(self, schema, system, payload):
        self.calls += 1
        facts = payload.get(
            "allowed_moves_with_deterministic_facts", payload.get("candidate_moves")
        )
        moves = sorted(
            facts, key=lambda f: (f["uci"] not in {"e7e5", "d8h4"}, f["uci"])
        )
        if schema is ProposalBatch:
            m = moves[0]
            return schema.model_validate(
                {
                    "proposals": [
                        dict(
                            agent=payload["specialty"]["role"],
                            move_uci=m["uci"],
                            move_san=m["san"],
                            rationale="Synthetic test proposal",
                            confidence=0.8,
                        )
                    ]
                }
            )
        return schema.model_validate(
            {
                "entries": [
                    dict(
                        move_uci=m["uci"],
                        rank=i,
                        utility=0.8,
                        confidence=0.8,
                        verdict="support",
                        reason="Synthetic test review",
                    )
                    for i, m in enumerate(moves, 1)
                ]
            }
        )


def fixture_system(config):
    return ChessSystem(config, provider=LegalProvider())


def wait_for_ai(state, game_id):
    # A queued barrier follows the worker and propagates no paid calls.
    state.pool.submit(lambda: None).result(timeout=20)
    return state.gameplay.get(game_id)


def test_full_match_uses_specialists_logs_exchange_and_ends_in_mate(tmp_path):
    state = DemoState(live=True, output=tmp_path, system_factory=fixture_system)
    try:
        store = state.gameplay
        g = store.create("white")
        g = store.move(g["id"], "f2f3", g["version"])
        store.start_ai(g["id"], g["version"])
        g = wait_for_ai(state, g["id"])
        assert g["history"][-1]["uci"] == "e7e5"
        assert (
            g["last_analysis"]["trace"]["metadata"]["provider_metrics"]["request_count"]
            == 15
        )
        assert {e["type"] for e in g["events"]} >= {
            "tool",
            "proposals",
            "initial",
            "messages",
            "revised",
            "decision",
        }
        g = store.move(g["id"], "g2g4", g["version"])
        store.start_ai(g["id"], g["version"])
        g = wait_for_ai(state, g["id"])
        assert g["status"] == "finished" and g["result"] == "0-1"
        assert g["termination"] == "checkmate" and not g["legal_moves"]
        assert g["history"][-1]["san"] == "Qh4#"
        assert "Qh4#" in g["pgn"]
        assert store.analysis(g["id"], 2)["trace"]["selected_move_uci"] == "e7e5"
    finally:
        state.close()
    resumed = DemoState(live=False, output=tmp_path)
    try:
        loaded = resumed.gameplay.get(g["id"])
        assert loaded["fen"] == g["fen"] and loaded["pgn"] == g["pgn"]
    finally:
        resumed.close()


def test_turn_legality_and_stale_version_are_authoritative(tmp_path):
    state = DemoState(live=True, output=tmp_path)
    try:
        s = state.gameplay
        g = s.create("white")
        with pytest.raises(ValueError):
            s.move(g["id"], "e2e5", 0)
        with pytest.raises(ValueError):
            s.start_ai(g["id"], 0)
        g = s.move(g["id"], "e2e4", 0)
        with pytest.raises(ValueError):
            s.move(g["id"], "d2d4", 0)
        with pytest.raises(ValueError):
            s.move(g["id"], "e7e5", 1)
        assert s.get(g["id"])["fen"] == g["fen"]
    finally:
        state.close()


def test_black_human_ai_starts_and_failure_preserves_board(tmp_path):
    def fail(config):
        raise RuntimeError("private error")

    state = DemoState(live=True, output=tmp_path, system_factory=fail)
    try:
        g = state.gameplay.create("black")
        state.gameplay.start_ai(g["id"], 0)
        failed = wait_for_ai(state, g["id"])
        assert failed["fen"] == chess.STARTING_FEN and failed["version"] == 0
        assert failed["error"] and "private" not in failed["error"]
        state.system_factory = fixture_system
        state.gameplay.start_ai(g["id"], 0)
        fixed = wait_for_ai(state, g["id"])
        assert fixed["version"] == 1 and fixed["turn"] == "black"
    finally:
        state.close()


@pytest.mark.parametrize(
    "fen,move,expected",
    [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", "g1"),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", "d6"),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n", "a8"),
    ],
)
def test_special_moves_use_rules_engine(tmp_path, fen, move, expected):
    state = DemoState(output=tmp_path)
    try:
        g = state.gameplay.create("white")
        state.gameplay.games[g["id"]]["board"] = chess.Board(fen)
        result = state.gameplay.move(g["id"], move, 0)
        assert chess.Board(result["fen"]).piece_at(chess.parse_square(expected))
    finally:
        state.close()


def test_resign_and_threefold_claim(tmp_path):
    state = DemoState(output=tmp_path)
    try:
        s = state.gameplay
        g = s.create("black")
        assert s.finish(g["id"], "resign")["result"] == "1-0"
        g = s.create("white")
        with pytest.raises(ValueError):
            s.finish(g["id"], "claim-draw")
        board = s.games[g["id"]]["board"]
        for move in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
            s._push(s.games[g["id"]], chess.Move.from_uci(move), "human")
        assert s.get(g["id"])["can_claim_draw"]
        assert s.finish(g["id"], "claim-draw")["result"] == "1/2-1/2"
    finally:
        state.close()


def test_http_game_routes_and_snapshot_are_safe(tmp_path):
    from test_demo import running_server, request_json
    from urllib.error import HTTPError

    state = DemoState(live=True, output=tmp_path, system_factory=fixture_system)
    with running_server(state) as url:
        with pytest.raises(HTTPError) as error:
            request_json(url + "/api/games", {"color": []}, origin=url)
        assert error.value.code == 400
        _, g = request_json(url + "/api/games", {"color": "white"}, origin=url)
        path = url + "/api/games/" + g["id"]
        with pytest.raises(HTTPError):
            request_json(
                path + "/move",
                {"move": "e2e4", "version": 0},
                origin="https://foreign.example",
            )
        _, g = request_json(path + "/move", {"move": "e2e4", "version": 0}, origin=url)
        _, pending = request_json(path + "/ai", {"version": g["version"]}, origin=url)
        wait_for_ai(state, g["id"])
        assert pending["version"] == 1 and len(pending["history"]) == 1
        _, completed = request_json(path)
        assert completed["version"] == 2 and not completed["busy"]
        _, analysis = request_json(path + "/analysis/2")
        assert analysis["trace"]["initial_fen"] == g["fen"]
