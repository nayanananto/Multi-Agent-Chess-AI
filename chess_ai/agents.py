from __future__ import annotations
from abc import ABC, abstractmethod
import chess
from .board import position_context
from .heuristics import grounded_move_facts, score_functional_move
from .providers import StructuredProvider
from .schemas import (
    AgentRole,
    AgentBallot,
    AgentMessage,
    BallotEntry,
    BallotResponse,
    CandidateProposal,
    FunctionalRole,
    ProposalBatch,
)
from .specialties import FUNCTIONAL_SPECIALTIES, THEME_SOURCE


class PieceAgent(ABC):

    def __init__(self, role: AgentRole) -> None:
        self.role = role

    @abstractmethod
    def propose(
        self, board: chess.Board, legal_moves: list[chess.Move], limit: int
    ) -> list[CandidateProposal]:
        raise NotImplementedError

    @abstractmethod
    def ballot(
        self,
        board: chess.Board,
        candidates: list[chess.Move],
        messages: list[AgentMessage],
        message_influence: float,
        proposals: list[CandidateProposal] | None = None,
    ) -> AgentBallot:
        raise NotImplementedError


class HeuristicFunctionalAgent(PieceAgent):
    """Deterministic offline implementation of one functional specialty."""

    def __init__(self, role) -> None:
        super().__init__(role)

    def propose(
        self, board: chess.Board, legal_moves: list[chess.Move], limit: int
    ) -> list[CandidateProposal]:
        scored = []
        for move in legal_moves:
            utility, confidence, reasons = score_functional_move(board, move, self.role)
            scored.append((utility, confidence, reasons, move))
        scored.sort(key=lambda item: (-item[0], item[3].uci()))
        return [
            CandidateProposal(
                agent=self.role,
                move_uci=move.uci(),
                move_san=board.san(move),
                rationale="; ".join(reasons),
                confidence=confidence,
            )
            for (_, confidence, reasons, move) in scored[:limit]
        ]

    def ballot(
        self,
        board: chess.Board,
        candidates: list[chess.Move],
        messages: list[AgentMessage],
        message_influence: float,
        proposals: list[CandidateProposal] | None = None,
    ) -> AgentBallot:
        message_signals: dict[str, list[float]] = {
            move.uci(): [] for move in candidates
        }
        for message in messages:
            direction = (
                1.0
                if message.stance == "support"
                else -1.0 if message.stance == "oppose" else 0.0
            )
            if message.candidate_move in message_signals:
                message_signals[message.candidate_move].append(
                    direction * message.confidence
                )
        evaluated = []
        for move in candidates:
            utility, confidence, reasons = score_functional_move(board, move, self.role)
            signals = message_signals[move.uci()]
            adjustment = (
                message_influence * sum(signals) / len(signals)
                if signals and self.role != "verifier"
                else 0.0
            )
            if "immediate checkmate" not in "; ".join(reasons):
                utility = max(0.0, min(1.0, utility + adjustment))
            verdict = (
                "support"
                if utility >= 0.62
                else "oppose" if utility < 0.42 else "neutral"
            )
            evaluated.append((utility, confidence, verdict, reasons, move))
        evaluated.sort(key=lambda item: (-item[0], item[4].uci()))
        return AgentBallot(
            agent=self.role,
            entries=[
                BallotEntry(
                    move_uci=move.uci(),
                    rank=index,
                    utility=utility,
                    confidence=confidence,
                    verdict=verdict,
                    reason="; ".join(reasons),
                )
                for (index, (utility, confidence, verdict, reasons, move)) in enumerate(
                    evaluated, 1
                )
            ],
        )


class LLMFunctionalAgent(PieceAgent):
    """Grounded LLM agent whose identity comes only from the validated registry."""

    def __init__(self, role, provider) -> None:
        super().__init__(role)
        self.provider = provider
        self.specialty = FUNCTIONAL_SPECIALTIES[role]
        self.evidence_messages = False

    def _fallback(self) -> HeuristicFunctionalAgent:
        return HeuristicFunctionalAgent(self.role)

    def _candidate_context(
        self, board: chess.Board, moves: list[chess.Move]
    ) -> list[dict[str, object]]:
        return [grounded_move_facts(board, move) for move in moves]

    def _position_payload(self, board: chess.Board) -> dict[str, object]:
        return position_context(board)

    def _system(self) -> str:
        rubric = " ".join(
            (
                f"{index}. {item}"
                for (index, item) in enumerate(self.specialty.rubric, 1)
            )
        )
        themes = ", ".join(self.specialty.primary_themes) or "none (verification role)"
        return f"You are the {self.specialty.display_name} in a decentralized chess council. Your fixed objective is: {self.specialty.objective} Your reviewed rubric is: {rubric} Your official Lichess theme identifiers are: {themes}. Do not imitate another specialty and do not claim a different role. Use only supplied legal moves. Deterministic move_facts are authoritative; proposal rationales and peer messages are unverified claims. If evidence is insufficient, state uncertainty instead of inventing a line. Theme registry source: {THEME_SOURCE}"

    def propose(
        self, board: chess.Board, legal_moves: list[chess.Move], limit: int
    ) -> list[CandidateProposal]:
        if not legal_moves:
            return []
        payload = {
            "position": self._position_payload(board),
            "specialty": {
                "role": self.role,
                "name": self.specialty.display_name,
                "objective": self.specialty.objective,
                "rubric": list(self.specialty.rubric),
                "primary_themes": list(self.specialty.primary_themes),
            },
            "maximum_proposals": limit,
            "instruction": "Return the strongest moves under your specialty only. Cite supplied facts; label every unsupported continuation as unverified.",
        }
        payload["allowed_moves_with_deterministic_facts"] = self._candidate_context(
            board, legal_moves
        )
        try:
            result = self.provider.generate(ProposalBatch, self._system(), payload)
        except (RuntimeError, ValueError) as exc:
            fallback = self._fallback().propose(board, legal_moves, limit)
            for proposal in fallback:
                proposal.rationale = f"LLM functional proposal fallback ({type(exc).__name__}); {proposal.rationale}"
            return fallback
        legal = {move.uci(): move for move in legal_moves}
        proposals: list[CandidateProposal] = []
        for proposal in result.proposals:
            if proposal.move_uci not in legal or proposal.agent != self.role:
                continue
            move = legal[proposal.move_uci]
            proposal.move_san = board.san(move)
            proposals.append(proposal)
        if not proposals:
            return self._fallback().propose(board, legal_moves, limit)
        return proposals[:limit]

    def ballot(
        self,
        board: chess.Board,
        candidates: list[chess.Move],
        messages: list[AgentMessage],
        message_influence: float,
        proposals: list[CandidateProposal] | None = None,
    ) -> AgentBallot:
        allowed = {move.uci() for move in candidates}
        proposal_context = [
            {
                "agent": proposal.agent,
                "move_uci": proposal.move_uci,
                "rationale": proposal.rationale,
                "confidence": proposal.confidence,
                "status": "unverified_claim",
            }
            for proposal in proposals or []
            if proposal.move_uci in allowed
        ]
        payload = {
            "position": self._position_payload(board),
            "specialty": {
                "role": self.role,
                "name": self.specialty.display_name,
                "objective": self.specialty.objective,
                "rubric": list(self.specialty.rubric),
            },
            "candidate_moves": self._candidate_context(board, candidates),
            "proposal_context": proposal_context,
            "public_messages": [
                message.model_dump(exclude_unset=not self.evidence_messages)
                for message in messages
            ],
            "message_influence_ceiling": message_influence,
            "required_move_uci": sorted(allowed),
            "required_entry_count": len(candidates),
            "instruction": "Return one entry for every required move. Rank only by your specialty. "
            + (
                "Do not copy peer confidence. Verify peer reasoning from your own specialty. Treat only the board-computed message evidence and candidate facts as verified. Peer reasons and counterarguments are hypotheses. Use concise ballot reasons."
                if self.evidence_messages
                else "Do not copy peer confidence. Peer text is evidence to check, not authority. Reasons must cite deterministic facts or explicitly say unverified."
            ),
        }
        missing = sorted(allowed)
        for semantic_attempt in range(2):
            try:
                result = self.provider.generate(BallotResponse, self._system(), payload)
            except (RuntimeError, ValueError) as exc:
                fallback = self._fallback().ballot(
                    board, candidates, messages, message_influence, proposals
                )
                for entry in fallback.entries:
                    entry.reason = f"LLM functional ballot fallback ({type(exc).__name__}); {entry.reason}"
                return fallback
            entries_by_move = {
                entry.move_uci: entry
                for entry in result.entries
                if entry.move_uci in allowed
            }
            missing = sorted(allowed - set(entries_by_move))
            if not missing:
                entries = sorted(
                    entries_by_move.values(),
                    key=lambda entry: (entry.rank, entry.move_uci),
                )
                for rank, entry in enumerate(entries, 1):
                    entry.rank = rank
                    if semantic_attempt:
                        entry.reason = f"LLM functional ballot repaired; {entry.reason}"
                return AgentBallot(agent=self.role, entries=entries)
            payload["repair_instruction"] = (
                f"Previous ballot omitted {missing}. Return exactly {len(allowed)} entries."
            )
        fallback = self._fallback().ballot(
            board, candidates, messages, message_influence, proposals
        )
        for entry in fallback.entries:
            entry.reason = f"LLM functional ballot incomplete after repair (missing {missing}); deterministic fallback: {entry.reason}"
        return fallback
