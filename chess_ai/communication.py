from __future__ import annotations
from collections import defaultdict
from .board import neighbors
from .schemas import (
    AgentBallot,
    AgentMessage,
    AgentRole,
    CandidateProposal,
    CommunicationEdge,
)


def build_messages(
    proposals: list[CandidateProposal],
    ballots: list[AgentBallot],
    edges: list[CommunicationEdge],
    *,
    min_strength: float,
    max_messages_per_agent: int,
) -> list[AgentMessage]:
    ballot_map = {ballot.agent: ballot for ballot in ballots}
    sent: dict[AgentRole, int] = defaultdict(int)
    messages: list[AgentMessage] = []
    seen: set[tuple[str, str, str]] = set()
    for proposal in proposals:
        owner_neighbors = neighbors(proposal.agent, edges, min_strength)
        for reviewer, relation in sorted(owner_neighbors.items()):
            if sent[reviewer] >= max_messages_per_agent:
                continue
            ballot = ballot_map.get(reviewer)
            if ballot is None:
                continue
            entry = next(
                (item for item in ballot.entries if item.move_uci == proposal.move_uci),
                None,
            )
            if entry is None:
                continue
            key = (reviewer, proposal.agent, proposal.move_uci)
            if key in seen:
                continue
            seen.add(key)
            messages.append(
                AgentMessage(
                    sender=reviewer,
                    recipient=proposal.agent,
                    candidate_move=proposal.move_uci,
                    stance=entry.verdict,
                    reason=entry.reason,
                    confidence=entry.confidence,
                    relation=relation,
                )
            )
            sent[reviewer] += 1
    return messages
