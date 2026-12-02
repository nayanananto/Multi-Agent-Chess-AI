"""Local demo server. Recorded playback is free; --live explicitly enables API runs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

import chess

from .config import load_config
from .demo_data import PROJECT_ROOT, WEB_ROOT, make_case, write_demo_data
from .orchestrator import ChessSystem
from .providers import OpenAIProviderError
from .gameplay import GameStore

ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/styles.css": ("styles.css", "text/css"),
    "/demo-data.js": ("demo-data.js", "text/javascript"),
    "/play": ("play.html", "text/html"),
    "/play.html": ("play.html", "text/html"),
    "/play.js": ("play.js", "text/javascript"),
    "/pieces.js": ("pieces.js", "text/javascript"),
}


def default_config_path():
    source_config = PROJECT_ROOT / "config/openai.toml"
    return (
        source_config
        if source_config.is_file()
        else Path(__file__).with_name("demo_config.toml")
    )


def validate_fen(value):
    if not isinstance(value, str) or len(value) > 200:
        raise ValueError("Enter a complete FEN position (six space-separated fields).")
    if len(value.split()) != 6:
        raise ValueError("A complete FEN has six space-separated fields.")
    try:
        board = chess.Board(value)
    except ValueError:
        raise ValueError(
            "This FEN could not be read. Check the board and turn fields."
        ) from None
    if not board.is_valid():
        raise ValueError(
            "This board is not a valid chess position. Check the kings, pawns and side to move."
        )
    if board.is_game_over():
        raise ValueError(
            "This position is already finished; there is no next move to select."
        )
    return board.fen()


class DemoState:
    def __init__(
        self, *, live=False, config=None, output=None, system_factory=ChessSystem
    ):
        self.live = live
        self.config = config or load_config(default_config_path())
        self.output = Path(output or Path.cwd() / "outputs/demo")
        self.system_factory = system_factory
        self.lock = Lock()
        self.jobs = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chess-demo")
        self.gameplay = GameStore(self)

    def status(self):
        with self.gameplay.lock, self.lock:
            return {
                "live_enabled": self.live,
                "model": self.config.llm.model,
                "busy": any(j["status"] == "running" for j in self.jobs.values())
                or any(g["busy"] for g in self.gameplay.games.values()),
            }

    def submit(self, fen):
        with self.gameplay.lock, self.lock:
            if any(j["status"] == "running" for j in self.jobs.values()) or any(
                g["busy"] for g in self.gameplay.games.values()
            ):
                raise RuntimeError(
                    "An analysis is already running. Please wait for it to finish."
                )
            while len(self.jobs) >= 20:
                self.jobs.pop(next(iter(self.jobs)))
            job_id = uuid4().hex
            self.jobs[job_id] = {
                "status": "running",
                "stage": "board",
                "detail": "Board validated. Starting the specialist workflow.",
            }
        self.pool.submit(self._run, job_id, fen)
        return job_id

    def _run(self, job_id, fen):
        def update(stage, detail):
            with self.lock:
                self.jobs[job_id].update(stage=stage, detail=detail)

        try:
            system = self.system_factory(self.config)
            trace = system.decide(fen, on_event=update)
            raw = trace.model_dump(mode="json")
            result = make_case(raw, case_id="live-" + job_id[:8])
            self.output.mkdir(parents=True, exist_ok=True)
            target = self.output / (job_id + ".json")
            temporary = target.with_suffix(".tmp")
            temporary.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
            temporary.replace(target)
            with self.lock:
                self.jobs[job_id].update(
                    status="complete",
                    stage="decision",
                    detail="Analysis complete. The full trace was saved locally.",
                    result=result,
                )
        except Exception as error:
            # Never send raw SDK errors, exception reprs, filesystem paths or keys to a client.
            message = (
                str(error)
                if isinstance(error, OpenAIProviderError)
                else "Analysis stopped. Check the local terminal and configuration before retrying."
            )
            with self.lock:
                self.jobs[job_id].update(status="error", error=message, detail=message)

    def job(self, job_id):
        with self.lock:
            return dict(self.jobs[job_id]) if job_id in self.jobs else None

    def close(self):
        self.pool.shutdown(wait=True)


def make_server(host="127.0.0.1", port=8765, *, state=None):
    state = state or DemoState()
    if ":" in host:
        raise ValueError(
            "Use the IPv4 localhost address 127.0.0.1 for this demo server."
        )
    if state.live and host not in {"127.0.0.1", "localhost"}:
        raise ValueError(
            "Live API mode binds to localhost only. Use replay mode for public hosting."
        )

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, content, content_type="application/json"):
            if content_type == "application/json":
                content = json.dumps(content, ensure_ascii=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path.startswith("/api/games/"):
                try:
                    parts = path.split("/")
                    if len(parts) == 6 and parts[4] == "analysis":
                        return self.respond(
                            200, state.gameplay.analysis(parts[3], parts[5])
                        )
                    return self.respond(200, state.gameplay.get(path.split("/")[-1]))
                except KeyError:
                    return self.respond(
                        404, {"error": "Match not found. Start a new match."}
                    )
            if path == "/api/status":
                return self.respond(200, state.status())
            if path.startswith("/api/jobs/"):
                job = state.job(path.removeprefix("/api/jobs/"))
                return self.respond(
                    200 if job else 404,
                    job
                    or {
                        "error": "Analysis not found. It may belong to an earlier server session."
                    },
                )
            if path == "/favicon.ico":
                return self.respond(204, b"", "image/x-icon")
            if path in ASSETS:
                filename, mime = ASSETS[path]
                source = WEB_ROOT / filename
                if source.is_file():
                    return self.respond(200, source.read_bytes(), mime)
            self.respond(404, {"error": "Page not found."})

        def do_POST(self):
            path = urlsplit(self.path).path
            if (
                path != "/api/analyze"
                and path != "/api/games"
                and not path.startswith("/api/games/")
            ):
                return self.respond(404, {"error": "Page not found."})
            # Block cross-site forms/fetches from spending a local API key.
            host_header = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            hostname = urlsplit("http://" + host_header).hostname
            if hostname not in {"127.0.0.1", "localhost", "::1"} or (
                origin and origin != "http://" + host_header
            ):
                return self.respond(
                    403, {"error": "Live requests must come from this local demo page."}
                )
            if not state.live:
                return self.respond(
                    403,
                    {
                        "error": "Live mode is off. Start the server with --live to enable OpenAI calls."
                    },
                )
            if (
                self.headers.get("Content-Type", "").split(";")[0].strip()
                != "application/json"
            ):
                return self.respond(415, {"error": "Send the position as JSON."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("The position request is empty or too large.")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Send an object containing a FEN position.")
                if path == "/api/analyze":
                    fen = validate_fen(payload.get("fen"))
            except (ValueError, UnicodeError) as error:
                return self.respond(
                    400,
                    {
                        "error": (
                            str(error)
                            if not isinstance(error, json.JSONDecodeError)
                            else "The position request is not valid JSON."
                        )
                    },
                )
            if path.startswith("/api/games"):
                try:
                    if path == "/api/games":
                        return self.respond(
                            201, state.gameplay.create(payload.get("color"))
                        )
                    parts = path.split("/")
                    if len(parts) != 5:
                        raise KeyError()
                    game_id, action = parts[3:]
                    if (
                        action in {"move", "ai"}
                        and type(payload.get("version")) is not int
                    ):
                        raise ValueError("Include the current board version.")
                    if action == "move":
                        result = state.gameplay.move(
                            game_id, payload.get("move"), payload["version"]
                        )
                    elif action == "ai":
                        return self.respond(
                            202, state.gameplay.start_ai(game_id, payload["version"])
                        )
                    elif action in {"resign", "claim-draw"}:
                        result = state.gameplay.finish(game_id, action)
                    else:
                        raise KeyError()
                    return self.respond(200, result)
                except KeyError:
                    return self.respond(404, {"error": "Match or action not found."})
                except ValueError as error:
                    return self.respond(400, {"error": str(error)})
            try:
                job_id = state.submit(fen)
            except RuntimeError as error:
                return self.respond(409, {"error": str(error)})
            self.respond(202, {"job_id": job_id})

        def log_message(self, format, *args):
            # Log routes/status, never request bodies or credentials.
            return

    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable paid OpenAI analysis from the local demo.",
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    args = parser.parse_args()
    if not (WEB_ROOT / "demo-data.js").is_file():
        write_demo_data()
    state = DemoState(live=args.live, config=load_config(args.config))
    try:
        server = make_server(args.host, args.port, state=state)
    except (OSError, ValueError) as error:
        state.close()
        parser.exit(1, str(error) + "\n")
    print(
        f"Multi-Agent Chess AI demo: http://{args.host}:{server.server_port}",
        flush=True,
    )
    print(
        (
            "Live OpenAI analysis ENABLED (API usage is billed)."
            if args.live
            else "Recorded replay only. No API calls or credentials needed."
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.close()


if __name__ == "__main__":
    main()
