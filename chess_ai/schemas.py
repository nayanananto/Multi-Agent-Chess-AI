"""Typed contracts exchanged by specialist agents and the orchestrator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

PieceRole = Literal["pawn", "knight", "bishop", "rook", "queen", "king"]
FunctionalRole = Literal[
    "forcing",
    "tactics",
    "material",
    "position",
    "endgame",
    "verifier",
]
AgentRole = PieceRole | FunctionalRole
Stance = Literal["support", "neutral", "oppose"]


class CandidateProposal(BaseModel):
    agent: AgentRole
    move_uci: str
    move_san: str
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0)


class ProposalBatch(BaseModel):
    proposals: list[CandidateProposal] = Field(default_factory=list)


class BallotEntry(BaseModel):
    move_uci: str
    rank: int = Field(ge=1)
    utility: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    verdict: Stance
    reason: str

    @field_validator("utility", mode="before")
    @classmethod
    def normalize_utility(cls, value: object) -> float:
        """Accept common 0-10/0-100 model scales and store one 0-1 scale."""
        number = float(value)  # type: ignore[arg-type]
        if number > 10.0:
            number /= 100.0
        elif number > 1.0:
            number /= 10.0
        return max(0.0, min(1.0, number))


class AgentBallot(BaseModel):
    agent: AgentRole
    entries: list[BallotEntry]


class BallotResponse(BaseModel):
    entries: list[BallotEntry]


class AgentMessage(BaseModel):
    sender: AgentRole
    recipient: AgentRole
    candidate_move: str
    stance: Stance
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)
    relation: str
    evidence: dict[str, object] = Field(default_factory=dict)
    alternative_move: str | None = None
    counterargument: str | None = None


class CommunicationEdge(BaseModel):
    source: AgentRole
    target: AgentRole
    relations: list[str]
    strength: float = Field(ge=0.0)


class ConsensusResult(BaseModel):
    selected_move: str
    method: Literal[
        "quorum",
        "runoff",
        "public_tiebreak",
    ]
    quorum_required: int
    announcements: dict[str, str]
    vote_counts: dict[str, int]
    borda_scores: dict[str, float]
    runoff_candidates: list[str] = Field(default_factory=list)


class EngineEvaluation(BaseModel):
    available: bool
    best_move: str | None = None
    best_score_cp: int | None = None
    selected_score_cp: int | None = None
    centipawn_loss: int | None = None
    depth: int | None = None
    error: str | None = None


class CouncilTrace(BaseModel):
    trace_version: str = "1.3"
    initial_fen: str
    side_to_move: Literal["white", "black"]
    provider: str
    communication_edges: list[CommunicationEdge]
    proposals: list[CandidateProposal]
    initial_ballots: list[AgentBallot]
    messages: list[AgentMessage]
    final_ballots: list[AgentBallot]
    consensus: ConsensusResult
    selected_move_uci: str
    selected_move_san: str
    resulting_fen: str
    engine_evaluation: EngineEvaluation | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class DatasetPosition(BaseModel):
    id: str
    fen: str
    expected_move_uci: str | None = None
    rating: int | None = None
    themes: list[str] = Field(default_factory=list)
    source: str = "custom"
