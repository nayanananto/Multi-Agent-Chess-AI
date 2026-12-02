"""Check evidence fidelity, special-move previews, and local API boundaries."""

from contextlib import contextmanager
import json
from pathlib import Path
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import chess
import pytest

from chess_ai.config import load_config
from chess_ai.demo import DemoState, default_config_path, make_server, validate_fen
from chess_ai.demo_data import PROJECT_ROOT, build_demo_data, move_facts
from chess_ai.orchestrator import ChessSystem
from test_openai_experiment import TraceProvider


@pytest.fixture(scope="module")
def data():
    return build_demo_data()


def test_demo_uses_exact_saved_outputs_and_matches_report(data):
    summary = data["summary"]
    assert (
        summary["positions"],
        summary["correct"],
        summary["initial_correct"],
        summary["baseline_correct"],
    ) == (20, 14, 13, 11)
    assert (summary["corrected"], summary["regressed"], summary["unchanged"]) == (
        2,
        1,
        17,
    )
    for case in data["cases"]:
        original = json.loads(
            (PROJECT_ROOT / case["record"]["trace"]).read_text(encoding="utf-8")
        )
        assert case["trace"] == original
        board = chess.Board(original["initial_fen"])
        assert case["board"]["legal_move_count"] == board.legal_moves.count()
        assert {m["uci"] for m in case["board"]["candidates"]} == {
            p["move_uci"] for p in original["proposals"]
        }
        for move in case["board"]["legal_moves"]:
            after = board.copy()
            after.push_uci(move["uci"])
            assert move["after_fen"] == after.fen()


@pytest.mark.parametrize(
    "fen,uci",
    [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
    ],
)
def test_move_preview_handles_castling_en_passant_and_promotion(fen, uci):
    board = chess.Board(fen)
    facts = move_facts(board, chess.Move.from_uci(uci))
    after = board.copy()
    after.push_uci(uci)
    assert chess.Board(facts["after_fen"]) == after
    assert (
        board.fen() == fen
    )  # Computing previews must never mutate the starting board.
    if uci == "e5d6":
        assert facts["capture"] and after.piece_at(chess.D5) is None
    if uci == "e1g1":
        assert after.piece_at(chess.F1).piece_type == chess.ROOK
    if uci == "a7a8q":
        assert facts["promotion"] == "queen"


@pytest.mark.parametrize(
    "fen",
    [None, "bad-fen", "8/8/8/8/8/8/8/8 w - - 0 1", "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1"],
)
def test_invalid_or_finished_live_positions_rejected(fen):
    with pytest.raises(ValueError):
        validate_fen(fen)


@contextmanager
def running_server(state):
    server = make_server(port=0, state=state)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        state.close()


def request_json(url, payload=None, *, origin=None, method=None):
    headers = {"Content-Type": "application/json"}
    if origin:
        headers["Origin"] = origin
    request = Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers=headers,
        method=method,
    )
    with urlopen(request, timeout=5) as response:
        return response.status, json.load(response)


def test_replay_server_serves_assets_without_api_calls(tmp_path):
    def forbidden(*args):
        pytest.fail("Replay must never instantiate an LLM provider.")

    state = DemoState(output=tmp_path, system_factory=forbidden)
    with running_server(state) as url:
        assert request_json(url + "/api/status")[1]["live_enabled"] is False
        for asset in ("/", "/app.js", "/styles.css", "/demo-data.js"):
            with urlopen(url + asset) as response:
                assert response.status == 200
                assert len(response.read()) > 100
        with pytest.raises(HTTPError) as error:
            request_json(url + "/api/analyze", {"fen": chess.STARTING_FEN}, origin=url)
        assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            urlopen(url + "/.env")
        assert error.value.code == 404


def test_live_request_progress_completion_and_checkpoint_without_paid_calls(
    data, tmp_path
):
    expected = next(case["trace"] for case in data["cases"] if case["id"] == "000Vc")
    stages = []
    started = Event()
    release = Event()

    class ReplaySystem:
        def __init__(self, config):
            self.system = ChessSystem(config, provider=TraceProvider(expected))

        def decide(self, fen, on_event):
            started.set()
            assert release.wait(5)

            def capture(stage, detail):
                stages.append(stage)
                on_event(stage, detail)

            return self.system.decide(fen, on_event=capture)

    state = DemoState(live=True, output=tmp_path, system_factory=ReplaySystem)
    with running_server(state) as url:
        with pytest.raises(HTTPError) as error:
            request_json(
                url + "/api/analyze",
                {"fen": expected["initial_fen"]},
                origin="https://unrelated.example",
            )
        assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            request_json(url + "/api/analyze", {"fen": "invalid"}, origin=url)
        assert error.value.code == 400
        status, response = request_json(
            url + "/api/analyze", {"fen": expected["initial_fen"]}, origin=url
        )
        assert status == 202 and started.wait(5)
        job_id = response["job_id"]
        assert request_json(url + "/api/status")[1]["busy"]
        with pytest.raises(HTTPError) as error:
            request_json(
                url + "/api/analyze", {"fen": expected["initial_fen"]}, origin=url
            )
        assert error.value.code == 409
        release.set()
        state.pool.shutdown(wait=True)
        result = request_json(url + "/api/jobs/" + job_id)[1]
        assert result["status"] == "complete"
        assert result["result"]["trace"]["selected_move_uci"] == "g6h5"
        assert result["result"]["expected_move_uci"] is None
        assert (tmp_path / (job_id + ".json")).is_file()
        assert stages == ["proposals", "initial", "messages", "revised", "decision"]
        assert not request_json(url + "/api/status")[1]["busy"]


def test_live_mode_cannot_be_exposed_publicly():
    state = DemoState(live=True)
    try:
        with pytest.raises(ValueError, match="localhost"):
            make_server("0.0.0.0", state=state)
    finally:
        state.close()


def test_packaged_demo_config_matches_evaluated_config(monkeypatch, tmp_path):
    expected = load_config(PROJECT_ROOT / "config/openai.toml")
    monkeypatch.setattr("chess_ai.demo.PROJECT_ROOT", tmp_path)
    assert load_config(default_config_path()) == expected
    state = DemoState()
    try:
        assert state.config == expected
        assert state.output == Path.cwd() / "outputs/demo"
    finally:
        state.close()


def test_ipv6_is_rejected_with_clear_ipv4_instruction():
    state = DemoState()
    try:
        with pytest.raises(ValueError, match="127.0.0.1"):
            make_server("::1", state=state)
    finally:
        state.close()


def test_failed_live_job_has_recoverable_state_and_no_raw_error_leak(tmp_path):
    def failing_system(config):
        raise RuntimeError("private-debug-value-that-must-stay-off-the-page")

    state = DemoState(live=True, output=tmp_path, system_factory=failing_system)
    job_id = state.submit(chess.STARTING_FEN)
    state.close()
    job = state.job(job_id)
    assert job["status"] == "error"
    assert "private-debug-value" not in json.dumps(job)
    assert not state.status()["busy"]
    assert not list(tmp_path.glob("*.json"))
