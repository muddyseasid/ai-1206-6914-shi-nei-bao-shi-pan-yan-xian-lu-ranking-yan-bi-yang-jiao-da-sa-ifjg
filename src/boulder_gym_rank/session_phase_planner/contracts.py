from __future__ import annotations

from dataclasses import dataclass, field

from boulder_gym_rank.wall_angle_div_mix import AngleQuotaAllocation

WARMUP_PHASE: str = "WARMUP"
WORK_PHASE: str = "WORK"
PEAK_PHASE: str = "PEAK"
PHASE_ORDER: tuple[str, ...] = (WARMUP_PHASE, WORK_PHASE, PEAK_PHASE)


@dataclass(frozen=True)
class SessionPhasePolicy:
    """Ability-ceiling, warm-up/peak, and high-fatigue grip safety policy."""

    ability_ceiling_gap: int = 2
    high_fatigue_threshold: float = 0.6
    small_edge_spacing_cm: float = 60.0
    peak_reserve_slots: int = 1
    dynamic_hold_styles: tuple[str, ...] = ("dyno",)


@dataclass(frozen=True)
class SessionPhaseCandidate:
    """Route candidate entering warm-up/peak session planning."""

    route_id: str
    wall_angle_type: str
    rerank_score: float
    send_probability: float = 0.5
    v_grade: int = 3
    hold_spacing_cm: float = 65.0
    hold_style: str = "crimp"


@dataclass(frozen=True)
class CeilingExcludedRoute:
    """Route rejected for being at least ability_ceiling_gap grades above the member ceiling."""

    route_id: str
    v_grade: int
    max_v_grade: int
    limit_v_grade: int
    reason_code: str = "ABOVE_ABILITY_CEILING"


@dataclass(frozen=True)
class SessionPhaseEntry:
    """Final ordered recommendation entry tagged with its warm-up/work/peak session phase."""

    route_id: str
    wall_angle_type: str
    final_position: int
    rerank_score: float
    send_probability: float
    v_grade: int
    phase: str
    high_load_grip: bool
    small_edge: bool
    dynamic_catch: bool
    constraint_relaxed: bool
    mix_reason: str


@dataclass(frozen=True)
class SessionPhasePlanResult:
    """Ordered phase-aware recommendation list plus ceiling and safety diagnostics."""

    entries: tuple[SessionPhaseEntry, ...]
    allocation: AngleQuotaAllocation
    excluded_above_ceiling: tuple[CeilingExcludedRoute, ...]
    warmup_available: bool
    high_fatigue: bool
    peak_guard_applied: bool
    peak_reserved_slots: int
    phase_distribution: dict[str, int] = field(default_factory=dict)
    angle_distribution: dict[str, int] = field(default_factory=dict)
    max_consecutive_observed: int = 0
    high_load_adjacency_relaxed_count: int = 0
    angle_diversity_relaxed_count: int = 0
    constraint_relaxed_count: int = 0
