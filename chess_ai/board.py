from __future__ import annotations
import chess
from .schemas import AgentRole, CommunicationEdge, PieceRole

ROLE_TO_TYPE: dict[PieceRole, int] = {
    "pawn": chess.PAWN,
    "knight": chess.KNIGHT,
    "bishop": chess.BISHOP,
    "rook": chess.ROOK,
    "queen": chess.QUEEN,
    "king": chess.KING,
}

TYPE_TO_ROLE: dict[int, PieceRole] = {
    value: key for (key, value) in ROLE_TO_TYPE.items()
}

ROLES: tuple[PieceRole, ...] = tuple(ROLE_TO_TYPE)


def legal_moves_by_role(board: chess.Board) -> dict[PieceRole, list[chess.Move]]:
    grouped: dict[PieceRole, list[chess.Move]] = {role: [] for role in ROLES}
    for move in board.legal_moves:
        piece = board.piece_at(move.from_square)
        if piece:
            grouped[TYPE_TO_ROLE[piece.piece_type]].append(move)
    return grouped


def position_context(board: chess.Board) -> dict[str, object]:
    grouped = legal_moves_by_role(board)
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "in_check": board.is_check(),
        "fullmove_number": board.fullmove_number,
        "board": str(board),
        "legal_moves": {
            role: [{"uci": move.uci(), "san": board.san(move)} for move in moves]
            for (role, moves) in grouped.items()
        },
    }


def neighbors(
    role: AgentRole, edges: list[CommunicationEdge], min_strength: float = 0.0
) -> dict[AgentRole, str]:
    result: dict[AgentRole, str] = {}
    for edge in edges:
        if edge.strength < min_strength:
            continue
        if edge.source == role:
            result[edge.target] = "+".join(edge.relations)
        elif edge.target == role:
            result[edge.source] = "+".join(edge.relations)
    return result
