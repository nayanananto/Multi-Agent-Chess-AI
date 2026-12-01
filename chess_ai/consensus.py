from __future__ import annotations
from collections import Counter, defaultdict
from .schemas import AgentBallot, ConsensusResult


def _rank_map(ballot: AgentBallot) -> dict[str, int]:
    return {entry.move_uci: entry.rank for entry in ballot.entries}


def borda_scores(ballots: list[AgentBallot]) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for ballot in ballots:
        count = len(ballot.entries)
        for entry in ballot.entries:
            points = max(0, count - entry.rank)
            confidence_factor = 0.75 + 0.25 * entry.confidence
            scores[entry.move_uci] += points * confidence_factor
    return dict(scores)


def reach_consensus(ballots: list[AgentBallot], quorum: int) -> ConsensusResult:
    if not ballots or not ballots[0].entries:
        raise ValueError("Consensus requires at least one non-empty ballot")
    announcements = {
        ballot.agent: min(ballot.entries, key=lambda entry: entry.rank).move_uci
        for ballot in ballots
    }
    counts = Counter(announcements.values())
    scores = borda_scores(ballots)
    plurality_move, plurality_count = sorted(
        counts.items(), key=lambda item: (-item[1], -scores.get(item[0], 0.0), item[0])
    )[0]
    if plurality_count >= quorum:
        return ConsensusResult(
            selected_move=plurality_move,
            method="quorum",
            quorum_required=quorum,
            announcements=announcements,
            vote_counts=dict(counts),
            borda_scores=scores,
        )
    top_two = [
        move
        for (move, _) in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[
            :2
        ]
    ]
    if len(top_two) == 1:
        return ConsensusResult(
            selected_move=top_two[0],
            method="public_tiebreak",
            quorum_required=quorum,
            announcements=announcements,
            vote_counts=dict(counts),
            borda_scores=scores,
            runoff_candidates=top_two,
        )
    runoff = Counter()
    for ballot in ballots:
        ranks = _rank_map(ballot)
        choice = min(top_two, key=lambda move: (ranks.get(move, 10000), move))
        runoff[choice] += 1
    ordered = sorted(
        runoff.items(), key=lambda item: (-item[1], -scores.get(item[0], 0.0), item[0])
    )
    selected, selected_count = ordered[0]
    method = "runoff" if selected_count > len(ballots) / 2 else "public_tiebreak"
    return ConsensusResult(
        selected_move=selected,
        method=method,
        quorum_required=quorum,
        announcements=announcements,
        vote_counts=dict(runoff),
        borda_scores=scores,
        runoff_candidates=top_two,
    )
