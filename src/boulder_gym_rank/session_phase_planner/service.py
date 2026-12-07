from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Iterable

from boulder_gym_rank.session_phase_planner.contracts import (
    PEAK_PHASE,
    PHASE_ORDER,
    WARMUP_PHASE,
    WORK_PHASE,
    CeilingExcludedRoute,
    SessionPhaseCandidate,
    SessionPhaseEntry,
    SessionPhasePlanResult,
    SessionPhasePolicy,
)
from boulder_gym_rank.wall_angle_div_mix import (
    CANONICAL_WALL_ANGLES,
    allocate_angle_quotas_decimal,
)


def _normalized_angle(angle: str) -> str:
    token = str(angle).strip().lower()
    return token if token in CANONICAL_WALL_ANGLES else token


class SessionPhasePlannerService:
    """Plan warm-up/work/peak ordering with ability ceilings and fatigue-safe adjacency.

    This layer consumes the calibrated candidates and produces the final recommendation
    list. It deliberately prioritizes the session narrative (warm-up before peak) and
    peak retention over wall-angle variety when high-load grip routes are scarce.
    """

    def __init__(self, policy: SessionPhasePolicy | None = None) -> None:
        self._policy = policy or SessionPhasePolicy()
        self._cache: dict[str, SessionPhasePlanResult] = {}
        self._last_fatigue_by_member: dict[str, float] = {}
        self._fatigue_invalidation_events: list[str] = []

    @property
    def policy(self) -> SessionPhasePolicy:
        """Return the active session phase policy."""
        return self._policy

    @property
    def cache_size(self) -> int:
        """Return number of cached phase plans."""
        return len(self._cache)

    @property
    def fatigue_invalidation_history(self) -> tuple[str, ...]:
        """Return member ids whose fatigue update invalidated prior orderings."""
        return tuple(self._fatigue_invalidation_events)

    def invalidate_for_fatigue(self, member_id: str, fatigue_ratio: float) -> int:
        """Discard all cached orderings because a newer fatigue feature supersedes them."""
        evicted = len(self._cache)
        self._cache.clear()
        self._last_fatigue_by_member[str(member_id)] = float(fatigue_ratio)
        self._fatigue_invalidation_events.append(str(member_id))
        return evicted

    def configure(self, policy: SessionPhasePolicy) -> None:
        """Update policy parameters and invalidate plans computed under the old policy."""
        self._policy = policy
        self._cache.clear()

    def plan(
        self,
        candidates: Iterable[SessionPhaseCandidate],
        *,
        member_id: str,
        max_v_grade: int,
        flash_v_grade: int,
        fatigue_ratio: float,
        angle_ratios: dict[str, object],
        target_k: int,
        window_size: int = 3,
        max_consecutive_same_angle: int = 1,
        policy: SessionPhasePolicy | None = None,
        use_cache: bool = True,
    ) -> SessionPhasePlanResult:
        """Order candidates by warm-up/peak session phase and apply fatigue safety rules."""
        active_policy = policy or self._policy

        # A fatigue feature update invalidates any ordering produced for an older value.
        previous_fatigue = self._last_fatigue_by_member.get(str(member_id))
        if previous_fatigue is not None and abs(previous_fatigue - float(fatigue_ratio)) > 1e-9:
            self.invalidate_for_fatigue(member_id, fatigue_ratio)
        else:
            self._last_fatigue_by_member[str(member_id)] = float(fatigue_ratio)

        deduped: dict[str, SessionPhaseCandidate] = {}
        for cand in candidates:
            deduped.setdefault(str(cand.route_id), cand)
        pool = sorted(
            deduped.values(),
            key=lambda c: (-float(c.rerank_score), -float(c.send_probability), c.route_id),
        )

        cache_key = self._cache_key(
            pool=pool,
            member_id=member_id,
            max_v_grade=max_v_grade,
            flash_v_grade=flash_v_grade,
            fatigue_ratio=fatigue_ratio,
            angle_ratios=angle_ratios,
            target_k=target_k,
            window_size=window_size,
            max_consecutive_same_angle=max_consecutive_same_angle,
            policy=active_policy,
        )
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return SessionPhasePlanResult(
                entries=cached.entries,
                allocation=cached.allocation,
                excluded_above_ceiling=cached.excluded_above_ceiling,
                warmup_available=cached.warmup_available,
                high_fatigue=cached.high_fatigue,
                peak_guard_applied=cached.peak_guard_applied,
                peak_reserved_slots=cached.peak_reserved_slots,
                phase_distribution=dict(cached.phase_distribution),
                angle_distribution=dict(cached.angle_distribution),
                max_consecutive_observed=cached.max_consecutive_observed,
                high_load_adjacency_relaxed_count=cached.high_load_adjacency_relaxed_count,
                angle_diversity_relaxed_count=cached.angle_diversity_relaxed_count,
                constraint_relaxed_count=cached.constraint_relaxed_count,
                separator_scarce=cached.separator_scarce,
                cache_hit=True,
            )

        # Hard ability ceiling: routes at least `ability_ceiling_gap` grades above the
        # member's max grade never enter the recommendation list.
        limit_v = int(max_v_grade) + max(0, int(active_policy.ability_ceiling_gap))
        excluded: list[CeilingExcludedRoute] = []
        eligible: list[SessionPhaseCandidate] = []
        for cand in pool:
            if int(cand.v_grade) >= limit_v:
                excluded.append(
                    CeilingExcludedRoute(
                        route_id=cand.route_id,
                        v_grade=int(cand.v_grade),
                        max_v_grade=int(max_v_grade),
                        limit_v_grade=limit_v,
                    )
                )
            else:
                eligible.append(cand)

        def phase_of(cand: SessionPhaseCandidate) -> str:
            # Peak takes precedence when flash grade equals the ability ceiling.
            if int(cand.v_grade) >= int(max_v_grade):
                return PEAK_PHASE
            if int(cand.v_grade) <= int(flash_v_grade):
                return WARMUP_PHASE
            return WORK_PHASE

        phase_pools: dict[str, list[SessionPhaseCandidate]] = {p: [] for p in PHASE_ORDER}
        for cand in eligible:
            phase_pools[phase_of(cand)].append(cand)
        for plist in phase_pools.values():
            plist.sort(key=lambda c: (-float(c.rerank_score), -float(c.send_probability), c.route_id))

        warmup_available = len(phase_pools[WARMUP_PHASE]) > 0
        high_fatigue = float(fatigue_ratio) >= float(active_policy.high_fatigue_threshold)

        def is_small_edge(cand: SessionPhaseCandidate) -> bool:
            return float(cand.hold_spacing_cm) < float(active_policy.small_edge_spacing_cm)

        def is_dynamic(cand: SessionPhaseCandidate) -> bool:
            style = str(cand.hold_style).strip().lower()
            return style in {str(s).strip().lower() for s in active_policy.dynamic_hold_styles}

        def is_high_load(cand: SessionPhaseCandidate) -> bool:
            return bool(is_small_edge(cand) or is_dynamic(cand))

        separator_count = sum(1 for c in eligible if not is_high_load(c))
        separator_scarce = high_fatigue and separator_count < max(1, int(target_k) // 3)

        peak_pool_len = len(phase_pools[PEAK_PHASE])
        peak_guard = high_fatigue and peak_pool_len > 0 and int(active_policy.peak_reserve_slots) > 0
        if peak_guard:
            reserve_cap = max(1, int(target_k) - 1) if warmup_available else int(target_k)
            peak_reserved = min(int(active_policy.peak_reserve_slots), peak_pool_len, reserve_cap)
        else:
            peak_reserved = 0

        if warmup_available:
            phase_order = (WARMUP_PHASE, PEAK_PHASE, WORK_PHASE)
            warmup_limit = max(1, int(target_k) - peak_reserved)
        else:
            phase_order = (PEAK_PHASE, WORK_PHASE, WARMUP_PHASE)
            warmup_limit = 0

        # Conserved angle quotas are used as a preference signal; phase order and
        # fatigue-safe adjacency take precedence over strict wall diversity.
        avail_counts = {ang: sum(1 for c in eligible if c.wall_angle_type == ang) for ang in CANONICAL_WALL_ANGLES}
        extra_angles = {c.wall_angle_type for c in eligible} - set(CANONICAL_WALL_ANGLES)
        for ang in sorted(extra_angles):
            avail_counts[ang] = sum(1 for c in eligible if c.wall_angle_type == ang)
        ratios = dict(angle_ratios)
        for ang in avail_counts:
            ratios.setdefault(ang, 0)
        allocation = allocate_angle_quotas_decimal(
            ratios,
            target_k=int(target_k),
            available_counts=avail_counts,
        )
        remaining_quota = dict(allocation.quotas_by_angle)

        selected: list[SessionPhaseEntry] = []
        used_ids: set[str] = set()
        last_cand: SessionPhaseCandidate | None = None
        warmup_selected = 0
        peak_selected = 0
        adjacency_relaxed = 0
        angle_relaxed = 0
        hard_relaxed = 0

        phase_idx = 0
        target_total = min(int(target_k), len(eligible))
        while len(selected) < target_total and phase_idx < len(phase_order):
            current_phase = phase_order[phase_idx]
            if current_phase == WARMUP_PHASE and warmup_selected >= warmup_limit:
                phase_idx += 1
                continue
            current_pool = [c for c in phase_pools[current_phase] if c.route_id not in used_ids]
            if not current_pool:
                phase_idx += 1
                continue

            picked, adj_relaxed, ang_relaxed, reason = self._pick_phase_candidate(
                current_pool=current_pool,
                last_cand=last_cand,
                remaining_quota=remaining_quota,
                high_fatigue=high_fatigue,
                is_high_load=is_high_load,
                max_streak=max(1, int(max_consecutive_same_angle)),
                window_size=max(1, int(window_size)),
                recent_entries=selected,
            )
            if picked is None:
                phase_idx += 1
                continue

            used_ids.add(picked.route_id)
            if remaining_quota.get(picked.wall_angle_type, 0) > 0:
                remaining_quota[picked.wall_angle_type] -= 1
            if adj_relaxed:
                adjacency_relaxed += 1
            if ang_relaxed:
                angle_relaxed += 1
            if adj_relaxed or ang_relaxed:
                hard_relaxed += 1
            if current_phase == WARMUP_PHASE:
                warmup_selected += 1
            elif current_phase == PEAK_PHASE:
                peak_selected += 1

            selected.append(
                SessionPhaseEntry(
                    route_id=picked.route_id,
                    wall_angle_type=_normalized_angle(picked.wall_angle_type),
                    final_position=len(selected) + 1,
                    rerank_score=float(picked.rerank_score),
                    send_probability=float(picked.send_probability),
                    v_grade=int(picked.v_grade),
                    phase=current_phase,
                    high_load_grip=is_high_load(picked),
                    small_edge=is_small_edge(picked),
                    dynamic_catch=is_dynamic(picked),
                    constraint_relaxed=bool(adj_relaxed),
                    mix_reason=reason,
                )
            )
            last_cand = picked

        # Peak retention guard: never let wall-angle diversity or warm-up slots crowd
        # out the reserved number of peak lines when the pool can supply them.
        if peak_guard and peak_selected < peak_reserved:
            available_peaks = [c for c in phase_pools[PEAK_PHASE] if c.route_id not in used_ids]
            while available_peaks and peak_selected < peak_reserved and selected:
                peak = available_peaks.pop(0)
                drop_idx = self._find_droppable_index(selected, phase=PEAK_PHASE)
                if drop_idx is None:
                    break
                dropped = selected.pop(drop_idx)
                used_ids.discard(dropped.route_id)
                used_ids.add(peak.route_id)
                selected.append(
                    SessionPhaseEntry(
                        route_id=peak.route_id,
                        wall_angle_type=_normalized_angle(peak.wall_angle_type),
                        final_position=0,
                        rerank_score=float(peak.rerank_score),
                        send_probability=float(peak.send_probability),
                        v_grade=int(peak.v_grade),
                        phase=PEAK_PHASE,
                        high_load_grip=is_high_load(peak),
                        small_edge=is_small_edge(peak),
                        dynamic_catch=is_dynamic(peak),
                        constraint_relaxed=True,
                        mix_reason="PEAK_RETENTION_SWAP",
                    )
                )
                peak_selected += 1

        # Re-establish the phase narrative: warm-up entries first, then peak, then work.
        # Within each phase keep the greedy order chosen above.
        ordered = sorted(
            selected,
            key=lambda e: (phase_order.index(e.phase), e.final_position),
        )
        final_entries = tuple(
            SessionPhaseEntry(
                route_id=e.route_id,
                wall_angle_type=e.wall_angle_type,
                final_position=idx + 1,
                rerank_score=e.rerank_score,
                send_probability=e.send_probability,
                v_grade=e.v_grade,
                phase=e.phase,
                high_load_grip=e.high_load_grip,
                small_edge=e.small_edge,
                dynamic_catch=e.dynamic_catch,
                constraint_relaxed=e.constraint_relaxed,
                mix_reason=e.mix_reason,
            )
            for idx, e in enumerate(ordered)
        )

        phase_dist = {p: sum(1 for e in final_entries if e.phase == p) for p in PHASE_ORDER}
        angle_dist = {
            ang: sum(1 for e in final_entries if e.wall_angle_type == ang)
            for ang in CANONICAL_WALL_ANGLES
            if any(e.wall_angle_type == ang for e in final_entries)
        }
        max_streak_obs = self._max_angle_streak(final_entries)

        result = SessionPhasePlanResult(
            entries=final_entries,
            allocation=allocation,
            excluded_above_ceiling=tuple(excluded),
            warmup_available=warmup_available,
            high_fatigue=high_fatigue,
            peak_guard_applied=peak_guard,
            peak_reserved_slots=peak_reserved,
            phase_distribution=phase_dist,
            angle_distribution=angle_dist,
            max_consecutive_observed=max_streak_obs,
            high_load_adjacency_relaxed_count=adjacency_relaxed,
            angle_diversity_relaxed_count=angle_relaxed,
            constraint_relaxed_count=hard_relaxed,
            separator_scarce=separator_scarce,
            cache_hit=False,
        )
        if use_cache:
            self._cache[cache_key] = result
        return result

    @staticmethod
    def _pick_phase_candidate(
        *,
        current_pool: list[SessionPhaseCandidate],
        last_cand: SessionPhaseCandidate | None,
        remaining_quota: dict[str, int],
        high_fatigue: bool,
        is_high_load: object,
        max_streak: int,
        window_size: int,
        recent_entries: list[SessionPhaseEntry],
    ) -> tuple[SessionPhaseCandidate | None, bool, bool, str]:
        last_angle = last_cand.wall_angle_type if last_cand else None
        last_high = bool(is_high_load(last_cand)) if last_cand else False  # type: ignore[operator]
        recent_angles = [e.wall_angle_type for e in recent_entries[-window_size:]]

        def adjacency_ok(cand: SessionPhaseCandidate) -> bool:
            if not high_fatigue:
                return True
            if last_cand is not None and last_high and bool(is_high_load(cand)):  # type: ignore[operator]
                return False
            return True

        def angle_ok(cand: SessionPhaseCandidate) -> bool:
            if last_angle is None:
                return True
            return cand.wall_angle_type != last_angle

        def window_ok(cand: SessionPhaseCandidate) -> bool:
            if last_angle is None:
                return True
            same_in_window = sum(1 for a in recent_angles if a == cand.wall_angle_type)
            if cand.wall_angle_type == last_angle and same_in_window >= max_streak:
                return False
            return True

        # Tier 1: all hard constraints plus quota headroom and window freshness.
        for cand in current_pool:
            if adjacency_ok(cand) and angle_ok(cand) and window_ok(cand) and remaining_quota.get(
                cand.wall_angle_type, 0
            ) > 0:
                return cand, False, False, "PHASE_QUOTA_WINDOW_OK"

        # Tier 2: honor fatigue adjacency/window, let angle quota fall back.
        for cand in current_pool:
            if adjacency_ok(cand) and angle_ok(cand) and window_ok(cand):
                return cand, False, False, "PHASE_WINDOW_OK_QUOTA_SHIFTED"

        # Tier 3: keep fatigue safety but relax wall-angle variety.
        for cand in current_pool:
            if adjacency_ok(cand):
                return cand, False, True, "PHASE_ANGLE_DIVERSITY_RELAXED"

        # Tier 4: separators are exhausted. Retain the peak/work line rather than drop it,
        # accepting a high-load adjacency violation and relaxing angle variety.
        for cand in current_pool:
            if angle_ok(cand):
                return cand, True, False, "HIGH_LOAD_ADJACENCY_RELAXED"

        if current_pool:
            return current_pool[0], True, True, "PHASE_CONSTRAINTS_RELAXED"
        return None, False, False, "EXHAUSTED"

    @staticmethod
    def _find_droppable_index(selected: list[SessionPhaseEntry], phase: str) -> int | None:
        for idx in range(len(selected) - 1, -1, -1):
            if selected[idx].phase != phase:
                return idx
        return None

    @staticmethod
    def _max_angle_streak(entries: tuple[SessionPhaseEntry, ...]) -> int:
        best = 0
        cur = 0
        prev = None
        for entry in entries:
            if entry.wall_angle_type == prev:
                cur += 1
            else:
                prev = entry.wall_angle_type
                cur = 1
            best = max(best, cur)
        return best

    def _cache_key(
        self,
        *,
        pool: list[SessionPhaseCandidate],
        member_id: str,
        max_v_grade: int,
        flash_v_grade: int,
        fatigue_ratio: float,
        angle_ratios: dict[str, object],
        target_k: int,
        window_size: int,
        max_consecutive_same_angle: int,
        policy: SessionPhasePolicy,
    ) -> str:
        payload = {
            "member_id": str(member_id),
            "max_v_grade": int(max_v_grade),
            "flash_v_grade": int(flash_v_grade),
            "fatigue_ratio": round(float(fatigue_ratio), 9),
            "angle_ratios": {str(k): str(v) for k, v in sorted(angle_ratios.items())},
            "target_k": int(target_k),
            "window_size": int(window_size),
            "max_consecutive_same_angle": int(max_consecutive_same_angle),
            "policy": asdict(policy),
            "candidates": [
                (
                    c.route_id,
                    c.wall_angle_type,
                    round(float(c.rerank_score), 9),
                    round(float(c.send_probability), 9),
                    int(c.v_grade),
                    round(float(c.hold_spacing_cm), 6),
                    str(c.hold_style),
                )
                for c in pool
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
