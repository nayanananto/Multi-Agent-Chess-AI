"""Schedule specialist analysis, peer reviews, and equal-preference aggregation."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import time

import chess

from .agents import HeuristicFunctionalAgent, LLMFunctionalAgent
from .communication import build_messages
from .consensus import reach_consensus
from .heuristics import tactical_safety_proposals
from .providers import OpenAIProvider
from .schemas import CouncilTrace
from .specialties import (
    FUNCTIONAL_ROLES,
    functional_interaction_graph,
    specialty_registry_payload,
)
from .stockfish import evaluate_selected_move


def announcements(rankings):
    return {
        ranking.agent: min(ranking.entries, key=lambda entry: entry.rank).move_uci
        for ranking in rankings
    }


def agreement(choices):
    return (
        max(Counter(choices.values()).values(), default=0) / len(choices)
        if choices
        else 0
    )


class ChessSystem:
    def __init__(self, config, *, provider=None):
        self.config = config
        if config.council.provider != "openai":
            raise ValueError(
                "This release supports the OpenAI experiment configuration."
            )
        self.architecture = "functional"
        self.roles = FUNCTIONAL_ROLES
        self.provider = provider if provider is not None else OpenAIProvider(config.llm)
        self.agents = {
            role: (
                HeuristicFunctionalAgent(role)
                if role == "verifier"
                else LLMFunctionalAgent(role, self.provider)
            )
            for role in self.roles
        }

    def _parallel(self, function, on_complete=None):
        results = {}
        with ThreadPoolExecutor(
            max_workers=self.config.council.max_workers
        ) as executor:
            pending = {executor.submit(function, role): role for role in self.roles}
            for future in as_completed(pending):
                role = pending[future]
                results[role] = future.result()
                if on_complete:
                    on_complete(role, results[role])
        return results

    def decide(self, fen, *, on_event=None, on_activity=None):
        def publish(kind, payload):
            if on_activity is not None:
                on_activity(kind, payload)

        def announce(stage, detail):
            if on_event is not None:
                on_event(stage, detail)

        started = time.perf_counter()
        before = self.provider.metrics()
        board = chess.Board(fen)
        if board.is_game_over():
            raise ValueError("Cannot select a move from a finished position.")
        settings = self.config.council
        legal = sorted(board.legal_moves, key=lambda move: move.uci())
        edges = functional_interaction_graph()
        publish(
            "tool",
            {
                "name": "python-chess",
                "legal_moves": [m.uci() for m in legal],
                "in_check": board.is_check(),
                "detail": "Computed legal moves and board status locally; this is a Python function, not an LLM tool invocation.",
            },
        )
        announce(
            "proposals",
            "Five model specialists and the local verifier are preparing proposals.",
        )
        generated = self._parallel(
            lambda role: self.agents[role].propose(
                board.copy(stack=False), legal, settings.max_candidates_per_agent
            ),
            on_complete=lambda role, value: publish(
                "agent",
                {
                    "role": role,
                    "stage": "proposals",
                    "proposals": [p.model_dump() for p in value],
                },
            ),
        )
        proposals = [proposal for role in self.roles for proposal in generated[role]]
        safety = []
        if settings.enable_tactical_safety_net:
            safety = tactical_safety_proposals(
                board,
                {proposal.move_uci for proposal in proposals},
                settings.max_tactical_safety_candidates,
                owner="forcing",
            )
            proposals.extend(safety)
        candidates_by_uci = {}
        for proposal in proposals:
            move = chess.Move.from_uci(proposal.move_uci)
            if move in board.legal_moves:
                candidates_by_uci[move.uci()] = move
        candidates = [candidates_by_uci[uci] for uci in sorted(candidates_by_uci)]
        if not candidates:
            raise RuntimeError("No legal candidate was produced.")
        publish("proposals", {"proposals": [p.model_dump() for p in proposals]})
        announce(
            "initial",
            "Agents are ranking the shared legal candidate set independently.",
        )
        initial_results = self._parallel(
            lambda role: self.agents[role].ballot(
                board.copy(stack=False), candidates, [], 0.0, proposals
            ),
            on_complete=lambda role, value: publish(
                "agent",
                {"role": role, "stage": "initial", "ranking": value.model_dump()},
            ),
        )
        initial = [initial_results[role] for role in self.roles]
        publish("initial", {"rankings": [b.model_dump() for b in initial]})
        announce(
            "messages", "Routing peer reviews along the specialist interaction graph."
        )
        messages = (
            build_messages(
                proposals,
                initial,
                edges,
                min_strength=settings.min_relation_strength,
                max_messages_per_agent=settings.max_messages_per_agent,
            )
            if settings.enable_communication
            else []
        )
        publish(
            "messages",
            {
                "messages": [m.model_dump() for m in messages],
                "edges": [e.model_dump() for e in edges],
            },
        )
        announce(
            "revised",
            "Agents are reviewing peer messages and revising candidate rankings.",
        )
        final_results = (
            self._parallel(
                lambda role: self.agents[role].ballot(
                    board.copy(stack=False),
                    candidates,
                    messages,
                    settings.message_influence,
                    proposals,
                ),
                on_complete=lambda role, value: publish(
                    "agent",
                    {"role": role, "stage": "revised", "ranking": value.model_dump()},
                ),
            )
            if settings.enable_communication
            else initial_results
        )
        final = [final_results[role] for role in self.roles]
        publish("revised", {"rankings": [b.model_dump() for b in final]})
        announce(
            "decision",
            "Combining equal top-choice preferences and verifying the selected move.",
        )
        first_choices, last_choices = announcements(initial), announcements(final)
        consensus = reach_consensus(final, settings.quorum)
        initial_selected = reach_consensus(initial, settings.quorum).selected_move
        selected = chess.Move.from_uci(consensus.selected_move)
        if selected not in board.legal_moves:
            raise AssertionError("Aggregation selected an illegal move.")
        publish("decision", consensus.model_dump())
        san = board.san(selected)
        evaluation = evaluate_selected_move(board, selected, self.config.stockfish)
        resulting = board.copy(stack=False)
        resulting.push(selected)
        changed = sorted(
            role for role in self.roles if first_choices[role] != last_choices[role]
        )
        after = self.provider.metrics()
        rankings = initial + final if settings.enable_communication else initial
        return CouncilTrace(
            initial_fen=fen,
            side_to_move="white" if board.turn else "black",
            provider="openai",
            communication_edges=edges,
            proposals=proposals,
            initial_ballots=initial,
            messages=messages,
            final_ballots=final,
            consensus=consensus,
            selected_move_uci=selected.uci(),
            selected_move_san=san,
            resulting_fen=resulting.fen(),
            engine_evaluation=evaluation,
            metadata={
                "created_at": datetime.now(timezone.utc).isoformat(),
                "agent_architecture": "functional",
                "model": self.config.llm.model,
                "agent_roles": list(self.roles),
                "deterministic_verifier": True,
                "specialty_registry": specialty_registry_payload(),
                "candidate_count": len(candidates),
                "message_count": len(messages),
                "tactical_safety_count": len(safety),
                "tactical_safety_moves": [proposal.move_uci for proposal in safety],
                "initial_selected_move": initial_selected,
                "initial_agreement": agreement(first_choices),
                "final_agreement": agreement(last_choices),
                "agreement_delta": agreement(last_choices) - agreement(first_choices),
                "initial_vote_counts": dict(Counter(first_choices.values())),
                "final_vote_counts": dict(Counter(last_choices.values())),
                "changed_agents": changed,
                "vote_change_count": len(changed),
                "proposal_fallback_count": sum(
                    "fallback" in p.rationale.lower() for p in proposals
                ),
                "ballot_repair_count": sum(
                    any("repaired" in e.reason.lower() for e in b.entries)
                    for b in rankings
                ),
                "ballot_fallback_count": sum(
                    any("fallback" in e.reason.lower() for e in b.entries)
                    for b in rankings
                ),
                "provider_metrics": {
                    key: after.get(key, 0) - before.get(key, 0)
                    for key in set(before) | set(after)
                },
                "runtime_seconds": time.perf_counter() - started,
            },
        )

    def decide_and_save(self, fen, output):
        trace = self.decide(fen)
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(target)
        return trace
