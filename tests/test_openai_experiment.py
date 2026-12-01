import io
import json
from pathlib import Path

import pytest

from chess_ai.config import load_config
from chess_ai.orchestrator import ChessSystem
from chess_ai.providers import OpenAIProvider
from chess_ai.schemas import BallotResponse, ProposalBatch

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads(
    (ROOT / "results/gpt4o_mini_20/multi_agent/summary.json").read_text()
)


class TraceProvider:
    """Replay recorded model responses to verify the complete decision pipeline."""

    def __init__(self, trace):
        self.trace = trace
        self.calls = 0

    def metrics(self):
        return {"request_count": self.calls}

    def generate(self, schema, system, payload):
        self.calls += 1
        role = payload["specialty"]["role"]
        if schema is ProposalBatch:
            proposals = [
                proposal
                for proposal in self.trace["proposals"]
                if proposal["agent"] == role
                and not proposal["rationale"].startswith("Tactical safety-net:")
            ]
            return ProposalBatch.model_validate({"proposals": proposals})
        stage = "final_ballots" if payload["public_messages"] else "initial_ballots"
        ranking = next(item for item in self.trace[stage] if item["agent"] == role)
        return schema.model_validate({"entries": ranking["entries"]})


@pytest.mark.parametrize("record", SUMMARY["records"], ids=lambda row: row["id"])
def test_complete_pipeline_reproduces_each_recorded_decision(record):
    expected = json.loads((ROOT / record["trace"]).read_text(encoding="utf-8"))
    config = load_config(ROOT / "config/openai.toml")
    provider = TraceProvider(expected)
    trace = ChessSystem(config, provider=provider).decide(expected["initial_fen"])
    assert trace.selected_move_uci == expected["selected_move_uci"]
    assert [item.model_dump() for item in trace.initial_ballots] == expected[
        "initial_ballots"
    ]
    assert [item.model_dump() for item in trace.final_ballots] == expected[
        "final_ballots"
    ]
    assert [item.model_dump() for item in trace.messages] == expected["messages"]
    assert {item.move_uci for item in trace.proposals} == {
        item["move_uci"] for item in expected["proposals"]
    }
    assert provider.calls == 15


def test_openai_request_uses_structured_output_without_reasoning_parameter(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    config = load_config(ROOT / "config/openai.toml")
    captured = []

    def respond(request, timeout):
        captured.append(json.loads(request.data))
        return io.StringIO(
            json.dumps(
                {
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {"type": "output_text", "text": '{"entries": []}'}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            )
        )

    monkeypatch.setattr("chess_ai.providers.urlopen", respond)
    provider = OpenAIProvider(config.llm)
    provider.generate(BallotResponse, "General test prompt", {})
    assert captured[0]["model"] == "gpt-4o-mini"
    assert captured[0]["text"]["format"]["strict"] is True
    assert "reasoning" not in captured[0]
    assert provider.metrics()["prompt_tokens"] == 10


def test_paired_results_and_communication_counts_match_report():
    single = json.loads(
        (ROOT / "results/gpt4o_mini_20/single_agent/summary.json").read_text()
    )
    records = SUMMARY["records"]
    assert [row["id"] for row in records] == [row["id"] for row in single["records"]]
    assert sum(row["exact_match"] for row in records) == 14
    assert sum(row["exact_match"] for row in single["records"]) == 11
    assert (
        sum(row["initial_selected_move"] == row["expected_move"] for row in records)
        == 13
    )
    changed = [
        row for row in records if row["initial_selected_move"] != row["selected_move"]
    ]
    assert len(changed) == 3 and sum(row["exact_match"] for row in changed) == 2
