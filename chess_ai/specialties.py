"""Deterministic functional-agent registry grounded in official Lichess themes.

The registry is code, not LLM output.  Agent identities, objectives, rubrics, and
theme assignments are validated at import time so a model cannot invent or
rename a specialty during a run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .schemas import CommunicationEdge, FunctionalRole

REGISTRY_VERSION = "2026.12.01"
THEME_SOURCE = (
    "https://github.com/lichess-org/lila/blob/master/"
    "modules/puzzle/src/main/PuzzleTheme.scala"
)

# Stable identifiers published by Lichess.  The functional registry below uses
# only identifiers in this allow-list.  It is intentionally stored locally so
# a run does not depend on network content or an LLM-generated taxonomy.
OFFICIAL_LICHESS_THEMES = frozenset(
    {
        "advancedPawn",
        "advantage",
        "attraction",
        "attackingF2F7",
        "backRankMate",
        "bishopEndgame",
        "capturingDefender",
        "castling",
        "clearance",
        "collinearMove",
        "crushing",
        "defensiveMove",
        "deflection",
        "discoveredAttack",
        "discoveredCheck",
        "doubleCheck",
        "endgame",
        "enPassant",
        "equality",
        "exposedKing",
        "fork",
        "hangingPiece",
        "interference",
        "intermezzo",
        "kingsideAttack",
        "knightEndgame",
        "mate",
        "mateIn1",
        "mateIn2",
        "mateIn3",
        "mateIn4",
        "mateIn5",
        "middlegame",
        "opening",
        "pawnEndgame",
        "pin",
        "promotion",
        "queenEndgame",
        "queenRookEndgame",
        "queensideAttack",
        "quietMove",
        "rookEndgame",
        "sacrifice",
        "skewer",
        "smotheredMate",
        "trappedPiece",
        "underPromotion",
        "xRayAttack",
        "zugzwang",
    }
)


@dataclass(frozen=True)
class SpecialtyDefinition:
    role: FunctionalRole
    display_name: str
    objective: str
    rubric: tuple[str, ...]
    primary_themes: tuple[str, ...]


FUNCTIONAL_SPECIALTIES: dict[FunctionalRole, SpecialtyDefinition] = {
    "forcing": SpecialtyDefinition(
        role="forcing",
        display_name="Forcing & Mate Analyst",
        objective="Find checks, forced replies, mating nets, and king-safety failures.",
        rubric=(
            "Prefer verified mate over every non-mating move.",
            "Check opponent replies and escape squares before claiming a forced line.",
            "Distinguish an immediate check from a genuinely forcing continuation.",
        ),
        primary_themes=(
            "mate",
            "mateIn1",
            "mateIn2",
            "mateIn3",
            "mateIn4",
            "mateIn5",
            "doubleCheck",
            "discoveredCheck",
            "exposedKing",
            "backRankMate",
            "smotheredMate",
            "attackingF2F7",
            "kingsideAttack",
            "queensideAttack",
        ),
    ),
    "tactics": SpecialtyDefinition(
        role="tactics",
        display_name="Tactical Motif Analyst",
        objective="Detect concrete tactical motifs and short forcing combinations.",
        rubric=(
            "Test forks, pins, skewers, discovered attacks, and overloaded defenders.",
            "Require a concrete target and follow-up before assigning high utility.",
            "Penalize attractive moves whose tactical claim has no legal continuation.",
        ),
        primary_themes=(
            "fork",
            "pin",
            "skewer",
            "discoveredAttack",
            "xRayAttack",
            "deflection",
            "attraction",
            "interference",
            "intermezzo",
            "clearance",
            "collinearMove",
        ),
    ),
    "material": SpecialtyDefinition(
        role="material",
        display_name="Material & Exchange Analyst",
        objective="Evaluate captures, exchanges, sacrifices, loose pieces, and conversion.",
        rubric=(
            "Account for the value captured and the likely recapture.",
            "Treat a sacrifice as unverified unless compensation is concrete.",
            "Prefer stable material gain over unsupported one-move gain.",
        ),
        primary_themes=(
            "capturingDefender",
            "hangingPiece",
            "trappedPiece",
            "sacrifice",
            "advantage",
            "crushing",
        ),
    ),
    "position": SpecialtyDefinition(
        role="position",
        display_name="Position & Defense Analyst",
        objective="Judge mobility, structure, quiet resources, defense, and long-term safety.",
        rubric=(
            "Check whether the move improves coordination or creates a lasting weakness.",
            "Search for defensive and quiet moves when forcing play is unsound.",
            "Do not override a verified tactic with a small positional preference.",
        ),
        primary_themes=(
            "opening",
            "middlegame",
            "quietMove",
            "defensiveMove",
            "equality",
            "castling",
        ),
    ),
    "endgame": SpecialtyDefinition(
        role="endgame",
        display_name="Endgame & Promotion Analyst",
        objective="Evaluate conversion, promotion races, king activity, and endgame technique.",
        rubric=(
            "Prioritize promotion timing, king activity, and passed-pawn control.",
            "Identify zugzwang and opposition claims only from legal continuations.",
            "Use endgame-specific evidence only when the deterministic phase is endgame.",
        ),
        primary_themes=(
            "endgame",
            "rookEndgame",
            "bishopEndgame",
            "pawnEndgame",
            "knightEndgame",
            "queenEndgame",
            "queenRookEndgame",
            "advancedPawn",
            "promotion",
            "underPromotion",
            "zugzwang",
        ),
    ),
    "verifier": SpecialtyDefinition(
        role="verifier",
        display_name="Legality & Claim Verifier",
        objective="Challenge unsupported claims and prefer candidates with reproducible evidence.",
        rubric=(
            "Treat deterministic move facts as authoritative and prose claims as hypotheses.",
            "Reject a claimed mate or capture when the supplied facts do not support it.",
            "Use uncertainty instead of inventing a continuation that was not supplied.",
        ),
        primary_themes=(),
    ),
}

FUNCTIONAL_ROLES: tuple[FunctionalRole, ...] = tuple(FUNCTIONAL_SPECIALTIES)


def validate_specialty_registry() -> None:
    expected_roles = {
        "forcing",
        "tactics",
        "material",
        "position",
        "endgame",
        "verifier",
    }
    if set(FUNCTIONAL_SPECIALTIES) != expected_roles:
        raise RuntimeError("Functional specialty registry has missing or unknown roles")
    names = [definition.display_name for definition in FUNCTIONAL_SPECIALTIES.values()]
    if len(names) != len(set(names)):
        raise RuntimeError("Functional specialty display names must be unique")
    assigned: dict[str, str] = {}
    for role, definition in FUNCTIONAL_SPECIALTIES.items():
        if definition.role != role:
            raise RuntimeError(f"Registry key/role mismatch for {role}")
        unknown = set(definition.primary_themes) - OFFICIAL_LICHESS_THEMES
        if unknown:
            raise RuntimeError(f"Unknown Lichess themes for {role}: {sorted(unknown)}")
        for theme in definition.primary_themes:
            if theme in assigned:
                raise RuntimeError(
                    f"Theme {theme} is assigned to both {assigned[theme]} and {role}"
                )
            assigned[theme] = role


def functional_interaction_graph() -> list[CommunicationEdge]:
    """Return the reviewed, versioned communication topology."""

    raw = (
        ("forcing", "tactics", "forcing_sequence", 2.0),
        ("forcing", "verifier", "verify_forced_claim", 2.0),
        ("tactics", "material", "tactical_material_trade", 1.5),
        ("tactics", "verifier", "verify_tactical_claim", 2.0),
        ("material", "position", "material_position_tradeoff", 1.0),
        ("material", "endgame", "conversion_tradeoff", 1.5),
        ("position", "endgame", "phase_transition", 1.5),
        ("position", "verifier", "verify_positional_claim", 1.0),
        ("endgame", "verifier", "verify_endgame_claim", 2.0),
    )
    return [
        CommunicationEdge(
            source=source,
            target=target,
            relations=[relation],
            strength=strength,
        )
        for source, target, relation, strength in raw
    ]


def specialty_registry_payload() -> dict[str, object]:
    return {
        "version": REGISTRY_VERSION,
        "theme_source": THEME_SOURCE,
        "agents": [asdict(FUNCTIONAL_SPECIALTIES[role]) for role in FUNCTIONAL_ROLES],
    }


validate_specialty_registry()
