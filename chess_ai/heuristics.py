from __future__ import annotations
import chess
from .board import TYPE_TO_ROLE
from .schemas import AgentRole, CandidateProposal, FunctionalRole, PieceRole

PIECE_VALUE = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.2,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

CENTER = {chess.D4, chess.E4, chess.D5, chess.E5}


def _captured_piece(board: chess.Board, move: chess.Move) -> chess.Piece | None:
    if board.is_en_passant(move):
        return chess.Piece(chess.PAWN, not board.turn)
    return board.piece_at(move.to_square)


def position_phase(board: chess.Board) -> str:
    """Classify the phase from move number and remaining non-pawn material."""
    non_pawn_material = sum(
        (
            PIECE_VALUE[piece.piece_type]
            for piece in board.piece_map().values()
            if piece.piece_type not in {chess.PAWN, chess.KING}
        )
    )
    if non_pawn_material <= 14.0:
        return "endgame"
    if board.fullmove_number <= 10 and non_pawn_material >= 40.0:
        return "opening"
    return "middlegame"


def grounded_move_facts(board: chess.Board, move: chess.Move) -> dict[str, object]:
    """Return deterministic facts supplied to functional agents as evidence."""
    if move not in board.legal_moves:
        raise ValueError(f"Illegal move: {move.uci()}")
    mover_color = board.turn
    moving_piece = board.piece_at(move.from_square)
    captured = _captured_piece(board, move)
    after = board.copy(stack=False)
    after.push(move)
    opponent_attackers = len(after.attackers(after.turn, move.to_square))
    friendly_defenders = len(after.attackers(mover_color, move.to_square))
    opponent_mate_in_one_replies: list[str] = []
    opponent_checking_replies: list[str] = []
    opponent_captures_on_destination: list[str] = []
    for reply in list(after.legal_moves):
        if after.is_capture(reply) and reply.to_square == move.to_square:
            opponent_captures_on_destination.append(reply.uci())
        reply_board = after.copy(stack=False)
        reply_board.push(reply)
        if reply_board.is_checkmate():
            opponent_mate_in_one_replies.append(reply.uci())
        elif reply_board.is_check():
            opponent_checking_replies.append(reply.uci())
    return {
        "uci": move.uci(),
        "san": board.san(move),
        "moving_piece": (
            chess.piece_name(moving_piece.piece_type) if moving_piece else "unknown"
        ),
        "moving_piece_value": (
            PIECE_VALUE.get(moving_piece.piece_type, 0.0) if moving_piece else 0.0
        ),
        "capture": captured is not None,
        "captured_piece": chess.piece_name(captured.piece_type) if captured else None,
        "captured_value": (
            PIECE_VALUE.get(captured.piece_type, 0.0) if captured else 0.0
        ),
        "gives_check": after.is_check(),
        "gives_checkmate": after.is_checkmate(),
        "promotion": (
            chess.piece_name(move.promotion) if move.promotion is not None else None
        ),
        "castling": board.is_castling(move),
        "destination_attackers": opponent_attackers,
        "destination_defenders": friendly_defenders,
        "destination_in_center": move.to_square in CENTER,
        "opponent_legal_replies": after.legal_moves.count(),
        "opponent_mate_in_one_replies": sorted(opponent_mate_in_one_replies),
        "opponent_checking_replies": sorted(opponent_checking_replies),
        "opponent_captures_on_destination": sorted(opponent_captures_on_destination),
        "phase": position_phase(board),
    }


FUNCTIONAL_WEIGHTS: dict[FunctionalRole, dict[str, float]] = {
    "forcing": {
        "mate": 0.72,
        "check": 0.24,
        "capture": 0.08,
        "promotion": 0.1,
        "safety": 0.04,
        "center": 0.0,
        "phase": 0.0,
    },
    "tactics": {
        "mate": 0.55,
        "check": 0.18,
        "capture": 0.18,
        "promotion": 0.12,
        "safety": 0.1,
        "center": 0.02,
        "phase": 0.0,
    },
    "material": {
        "mate": 0.5,
        "check": 0.04,
        "capture": 0.34,
        "promotion": 0.22,
        "safety": 0.15,
        "center": 0.01,
        "phase": 0.02,
    },
    "position": {
        "mate": 0.5,
        "check": 0.05,
        "capture": 0.07,
        "promotion": 0.08,
        "safety": 0.25,
        "center": 0.16,
        "phase": 0.05,
    },
    "endgame": {
        "mate": 0.55,
        "check": 0.05,
        "capture": 0.12,
        "promotion": 0.38,
        "safety": 0.12,
        "center": 0.04,
        "phase": 0.2,
    },
    "verifier": {
        "mate": 0.7,
        "check": 0.1,
        "capture": 0.1,
        "promotion": 0.14,
        "safety": 0.22,
        "center": 0.01,
        "phase": 0.0,
    },
}


def score_functional_move(
    board: chess.Board, move: chess.Move, evaluator: FunctionalRole
) -> tuple[float, float, list[str]]:
    """Transparent fallback score for one functional specialty."""
    facts = grounded_move_facts(board, move)
    captured_value = float(facts["captured_value"])
    attackers = int(facts["destination_attackers"])
    defenders = int(facts["destination_defenders"])
    safety = max(0.0, min(1.0, 0.55 + 0.15 * defenders - 0.22 * attackers))
    features = {
        "mate": 1.0 if facts["gives_checkmate"] else 0.0,
        "check": 1.0 if facts["gives_check"] else 0.0,
        "capture": captured_value / 9.0,
        "promotion": 1.0 if facts["promotion"] else 0.0,
        "safety": safety,
        "center": 1.0 if facts["destination_in_center"] else 0.0,
        "phase": 1.0 if facts["phase"] == "endgame" else 0.0,
    }
    weights = FUNCTIONAL_WEIGHTS[evaluator]
    utility = 0.16 + sum((features[key] * weight for (key, weight) in weights.items()))
    utility = max(0.0, min(1.0, utility))
    reasons: list[str] = []
    if facts["gives_checkmate"]:
        reasons.append("deterministic facts confirm immediate checkmate")
    elif facts["gives_check"]:
        reasons.append("deterministic facts confirm check")
    if facts["capture"]:
        reasons.append(f"captures {facts['captured_piece']}")
    if facts["promotion"]:
        reasons.append(f"promotes to {facts['promotion']}")
    if attackers > defenders:
        reasons.append("destination has more attackers than defenders")
    elif defenders:
        reasons.append("destination has at least as many defenders as attackers")
    if evaluator == "endgame" and facts["phase"] != "endgame":
        reasons.append("endgame specialty has limited phase relevance")
    if not reasons:
        reasons.append(
            "no deterministic forcing feature; positional claim is uncertain"
        )
    confidence = min(0.98, 0.55 + 0.35 * abs(utility - 0.5))
    if facts["gives_checkmate"]:
        confidence = 0.99
    return (utility, confidence, reasons)


def tactical_safety_proposals(
    board: chess.Board,
    existing_moves: set[str],
    limit: int,
    owner: AgentRole | None = None,
) -> list[CandidateProposal]:
    """Inject forcing legal moves so proposal mistakes cannot hide obvious tactics."""
    if limit <= 0:
        return []
    forcing: list[tuple[tuple[float, ...], chess.Move, PieceRole, list[str]]] = []
    for move in board.legal_moves:
        if move.uci() in existing_moves:
            continue
        piece = board.piece_at(move.from_square)
        if piece is None:
            continue
        role = TYPE_TO_ROLE[piece.piece_type]
        captured = _captured_piece(board, move)
        after = board.copy(stack=False)
        after.push(move)
        mate = after.is_checkmate()
        check = after.is_check()
        promotion = move.promotion is not None
        if not (mate or check or captured or promotion):
            continue
        reasons: list[str] = []
        if mate:
            reasons.append("mate in one")
        elif check:
            reasons.append("forcing check")
        if captured:
            reasons.append(f"captures {chess.piece_name(captured.piece_type)}")
        if promotion:
            reasons.append("promotion")
        capture_value = PIECE_VALUE.get(captured.piece_type, 0.0) if captured else 0.0
        priority = (
            1.0 if mate else 0.0,
            1.0 if promotion else 0.0,
            1.0 if check else 0.0,
            capture_value,
        )
        forcing.append((priority, move, role, reasons))
    forcing.sort(key=lambda item: (tuple((-value for value in item[0])), item[1].uci()))
    mates = [item for item in forcing if item[0][0] == 1.0]
    others = [item for item in forcing if item[0][0] != 1.0]
    selected = mates + others[: max(0, limit - len(mates))]
    return [
        CandidateProposal(
            agent=owner or role,
            move_uci=move.uci(),
            move_san=board.san(move),
            rationale="Tactical safety-net: " + "; ".join(reasons),
            confidence=1.0 if priority[0] else 0.8,
        )
        for (priority, move, role, reasons) in selected
    ]
