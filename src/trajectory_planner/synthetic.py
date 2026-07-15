"""Procedurally generates a fully synthetic, multi-agent road scenario for
the interactive simulation viewer -- no Argoverse 2 data and, by default, no
trained model involved. Exists to work around a real limitation of the
AV2-driven simulation: a scenario's `log_map_archive` only covers the local
area around that scenario's original recording (a few hundred meters), so a
60s closed-loop rollout can drive agents past the edge of the mapped area
(see README). Here the road is a closed loop generated to exactly the size
we choose, so agents can never drive off the map -- they just loop.

Traffic is driven by IDM (Intelligent Driver Model) car-following plus a
simple MOBIL-style lane-change rule -- safety gap check on the target lane
then an acceleration-improvement incentive -- so vehicles can change lanes
among same-direction lanes when it's both safe and worthwhile.

`simulate_traffic` returns raw world-frame tracks and can be used two ways:
  - `generate_synthetic_scenario` wraps it end-to-end into the JSON schema
    `simulate.export_simulation_json` writes, for a purely procedural demo.
  - `scripts/simulate_synthetic.py` uses just the first NUM_OBS steps as a
    warm-up history, then hands off to a trained model via
    `trajectory_planner.simulate.rollout` for the rest -- seeing how a model
    trained only on real driving logs behaves on lane geometry/interactions
    (multi-lane, lane changes) it never saw in training.
"""

import bisect

import numpy as np

TIMESTEP_SECONDS = 0.1
VEHICLE_LENGTH = 4.5
LANE_WIDTH = 3.5
ROAD_MARGIN = 1.0  # extra half-width beyond the outermost lane edge, for drivable-area fill

# IDM (Intelligent Driver Model) car-following parameters, chosen well inside
# the MAX_ACCEL / MAX_LATERAL_ACCEL bounds in losses.py (4.0 m/s^2 each) so
# the generated trajectories are always kinematically plausible by
# construction rather than needing to be checked/clipped after the fact.
IDM_MAX_ACCEL = 1.5  # m/s^2
IDM_COMFORT_DECEL = 2.0  # m/s^2
IDM_MIN_GAP = 5.0  # m
IDM_TIME_HEADWAY = 1.5  # s

# Simple MOBIL-style lane-change rule: safe if both the gap ahead and behind
# in the target lane clear a minimum, worthwhile if it improves acceleration
# by more than a small incentive margin (avoids constant flip-flopping).
LANE_CHANGE_MIN_GAP = 8.0  # m
LANE_CHANGE_INCENTIVE = 0.3  # m/s^2
LANE_CHANGE_COOLDOWN_S = 5.0  # s, minimum time between an agent's lane changes (must exceed the transition duration)
LANE_CHANGE_EVAL_INTERVAL_S = 1.0  # s, how often an agent reconsiders lanes
LANE_CHANGE_TRANSITION_S = 3.0  # s, how long the rendered position takes to blend into the new lane


def stadium_total_length(straight_length: float, corner_radius: float) -> float:
    return 2 * straight_length + 2 * np.pi * corner_radius


def _lane_total_length(straight_length: float, radius: float) -> float:
    return 2 * straight_length + 2 * np.pi * radius


def _lane_path_point(
    s: float, straight_length: float, corner_radius: float, offset: float
) -> tuple[float, float, float]:
    """Exact closed-form position/heading at arc length `s` along a closed,
    counter-clockwise "stadium" (rounded-rectangle) lane offset by `offset`
    from the centerline (positive = toward the arc centers).

    Deliberately parameterized by *this lane's own* arc length -- using
    radius `corner_radius - offset` throughout, including for the segment
    boundaries -- rather than by centerline arc length with a constant
    cartesian offset applied afterward. The latter is what an earlier
    version of this function did, and it silently breaks the "constant `s`
    rate = constant cartesian speed" invariant every kinematic calculation
    here depends on: an offset point sweeping the *centerline's* arc length
    traces a circle of a different radius, so its true cartesian speed is
    scaled by (corner_radius - offset) / corner_radius on curves but not on
    straights -- a discontinuity right at every straight/arc boundary. That
    produced real (not noise-amplified) speed drops of ~20% in one 0.1s
    step for an outer lane, i.e. genuine ~19 m/s^2 spikes once
    double-differenced. Parameterizing by this lane's own radius throughout
    makes `s`-rate equal cartesian speed everywhere, straight or arc.
    """
    L = straight_length
    r = corner_radius - offset
    arc = np.pi * r
    total = 2 * L + 2 * arc
    s = s % total

    if s < L:
        return s, -corner_radius + offset, 0.0
    s -= L
    if s < arc:
        angle = -np.pi / 2 + s / r
        return L + r * np.cos(angle), r * np.sin(angle), angle + np.pi / 2
    s -= arc
    if s < L:
        return L - s, corner_radius - offset, np.pi
    s -= L
    angle = np.pi / 2 + s / r
    return r * np.cos(angle), r * np.sin(angle), angle + np.pi / 2


def _sample_stadium_polyline(straight_length: float, corner_radius: float, ds: float = 1.0) -> np.ndarray:
    """Dense sample of the centerline for drawing the static map background
    only (not used for any agent kinematics, so its resolution doesn't
    matter the way it would for differenced quantities). Lane centerlines
    for rendering are then a constant cartesian offset from these samples --
    unlike agent motion, that's geometrically exact for a static polyline
    (each offset point still lands exactly on the true concentric curve;
    only the arc-length spacing of the *samples* is uneven, which doesn't
    matter for drawing a line)."""
    total = stadium_total_length(straight_length, corner_radius)
    n = max(int(total / ds), 3)
    s_vals = np.linspace(0.0, total, n, endpoint=False)
    pts_hdg = [_lane_path_point(float(s), straight_length, corner_radius, 0.0) for s in s_vals]
    return np.array(pts_hdg, dtype=np.float64)  # (N, 3): x, y, heading


def _chunk_polyline(points: np.ndarray, chunk_size: int = 10) -> list[np.ndarray]:
    """Splits a long polyline into short, contiguous chunks.

    `select_nearby_polylines` picks the candidate nearest to the agent's
    position but then keeps only its *first* MAP_SEGMENT_POINTS points (by
    original index) -- fine for real AV2 lane segments, which are already
    short, but the raw stadium centerline is one ~580-point loop, so without
    chunking, whichever lane is "nearest" would still only ever contribute
    the few points near its arc-length-0 start, regardless of where the
    agent actually is. Chunking to real AV2-segment scale first makes the
    nearest chunk actually local to the agent."""
    return [points[i : i + chunk_size] for i in range(0, len(points), chunk_size)]


def _lane_offset(direction: str, lane_index: int, lane_width: float) -> float:
    """Same-direction lanes stack outward from the centerline on one side;
    the two directions sit on opposite sides, like a real two-way road."""
    base = lane_width / 2 + lane_index * lane_width
    return base if direction == "forward" else -base


def _idm_accel(v: float, gap: float, delta_v: float, desired_v: float) -> float:
    """Intelligent Driver Model acceleration: smoothly accelerates toward
    `desired_v` when clear, brakes to keep a speed-dependent safe gap
    otherwise. `gap` is bumper-to-bumper distance to the leader, `delta_v` is
    (this agent's speed - leader's speed).
    """
    s_star = IDM_MIN_GAP + max(
        0.0, v * IDM_TIME_HEADWAY + v * delta_v / (2 * np.sqrt(IDM_MAX_ACCEL * IDM_COMFORT_DECEL))
    )
    accel = IDM_MAX_ACCEL * (1 - (v / desired_v) ** 4 - (s_star / max(gap, 0.1)) ** 2)
    return float(np.clip(accel, -IDM_COMFORT_DECEL, IDM_MAX_ACCEL))


def _central_diff(xy: np.ndarray) -> np.ndarray:
    """Per-step displacement vectors: central difference for interior points
    (smoother, since it doesn't privilege forward/backward), one-sided at
    the two ends. Divide by dt separately to get velocity."""
    n = len(xy)
    d = np.zeros_like(xy)
    if n < 2:
        return d
    d[1:-1] = (xy[2:] - xy[:-2]) / 2
    d[0] = xy[1] - xy[0]
    d[-1] = xy[-1] - xy[-2]
    return d


def simulate_traffic(
    num_agents: int = 10,
    num_steps: int = 600,
    dt: float = TIMESTEP_SECONDS,
    straight_length: float = 150.0,
    corner_radius: float = 45.0,
    lane_width: float = LANE_WIDTH,
    num_forward_lanes: int = 2,
    num_reverse_lanes: int = 1,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray]]]:
    """Drives `num_agents` vehicles around a closed multi-lane oval for
    `num_steps` via IDM car-following plus lane changes among same-direction
    lanes. Returns (world_history, map_data):
      world_history[agent_id]: (num_steps, 5) [x, y, vx, vy, heading],
        float32, in the same world-frame convention as
        simulate.load_world_frame_tracks -- so this can seed
        simulate.rollout()'s past_by_agent directly.
      map_data: {"drivable_areas": [...], "lane_centerlines": [...]}, each a
        list of (N, 2) float64 world-frame polygons/polylines.

    corner_radius default (45m) and the desired-speed range below are chosen
    so v^2 / corner_radius stays under MAX_LATERAL_ACCEL (4.0 m/s^2) even at
    the fastest agent's cruise speed, with margin.
    """
    rng = np.random.default_rng(seed)
    reference_length = stadium_total_length(straight_length, corner_radius)  # shared reference, cross-lane gap checks only
    half_road = max(num_forward_lanes, num_reverse_lanes) * lane_width + ROAD_MARGIN
    eval_interval_steps = max(int(round(LANE_CHANGE_EVAL_INTERVAL_S / dt)), 1)

    groups = [("forward", i) for i in range(num_forward_lanes)] + [
        ("reverse", i) for i in range(num_reverse_lanes)
    ]
    agent_group = [groups[i % len(groups)] for i in range(num_agents)]
    members_by_group = {g: [i for i, ag in enumerate(agent_group) if ag == g] for g in groups}

    state: dict[int, dict] = {}
    for g, idxs in members_by_group.items():
        n = len(idxs)
        direction, lane_index = g
        offset = _lane_offset(direction, lane_index, lane_width)
        own_len = _lane_total_length(straight_length, corner_radius - offset)
        for j, agent_idx in enumerate(idxs):
            desired_v = float(rng.uniform(8.0, 11.0))
            state[agent_idx] = {
                "direction": direction,
                "lane": lane_index,
                "offset": offset,
                "own_length": own_len,
                "u": float((j / n) * own_len + rng.uniform(-5.0, 5.0)) % own_len,
                "v": desired_v * float(rng.uniform(0.85, 1.0)),
                "desired_v": desired_v,
                "transition_elapsed": None,  # None = not currently blending into a new lane
                "prev_offset": None,
                "prev_own_length": None,
                "cooldown": float(rng.uniform(0.0, LANE_CHANGE_COOLDOWN_S)),
            }

    raw_xy: dict[int, list[tuple[float, float]]] = {i: [] for i in range(num_agents)}

    def reference_progress(u: float, own_length: float) -> float:
        """Approximate common-scale progress for cross-lane gap comparisons
        only -- exact within a lane (same own_length cancels out), a mild
        approximation (bounded by how much offset/radius differs between the
        two lanes being compared) across lanes. `u` already increases
        monotonically with travel progress for both directions (position
        rendering separately maps it to the correct physical location for
        reverse lanes), so no direction-dependent sign is needed here."""
        return (u / own_length) * reference_length

    for step in range(num_steps):
        groups_now: dict[tuple[str, int], list[int]] = {}
        for i in range(num_agents):
            groups_now.setdefault((state[i]["direction"], state[i]["lane"]), []).append(i)
        group_order = {key: sorted(idxs, key=lambda i: state[i]["u"]) for key, idxs in groups_now.items()}

        accels = {}
        for order in group_order.values():
            n = len(order)
            for k, agent_idx in enumerate(order):
                st = state[agent_idx]
                if n == 1:
                    accels[agent_idx] = IDM_MAX_ACCEL * (1 - (st["v"] / st["desired_v"]) ** 4)
                    continue
                leader_idx = order[(k + 1) % n]
                gap = (state[leader_idx]["u"] - st["u"]) % st["own_length"] - VEHICLE_LENGTH
                delta_v = st["v"] - state[leader_idx]["v"]
                accels[agent_idx] = _idm_accel(st["v"], gap, delta_v, st["desired_v"])

        for agent_idx in range(num_agents):
            st = state[agent_idx]
            st["cooldown"] = max(0.0, st["cooldown"] - dt)
            if st["cooldown"] > 0.0 or (step + agent_idx) % eval_interval_steps != 0:
                continue

            direction = st["direction"]
            n_lanes = num_forward_lanes if direction == "forward" else num_reverse_lanes
            self_ref = reference_progress(st["u"], st["own_length"])
            best_lane, best_accel = None, accels[agent_idx] + LANE_CHANGE_INCENTIVE
            for cand_lane in (st["lane"] - 1, st["lane"] + 1):
                if cand_lane < 0 or cand_lane >= n_lanes:
                    continue
                order = group_order.get((direction, cand_lane), [])
                if not order:
                    cand_accel = IDM_MAX_ACCEL * (1 - (st["v"] / st["desired_v"]) ** 4)
                else:
                    refs_by_agent = {i: reference_progress(state[i]["u"], state[i]["own_length"]) for i in order}
                    refs = sorted(refs_by_agent.values())
                    idx = bisect.bisect_left(refs, self_ref)
                    leader_ref = refs[idx % len(refs)]
                    follower_ref = refs[(idx - 1) % len(refs)]
                    if len(refs) == 1:
                        gap_ahead = gap_behind = reference_length
                    else:
                        gap_ahead = (leader_ref - self_ref) % reference_length - VEHICLE_LENGTH
                        gap_behind = (self_ref - follower_ref) % reference_length - VEHICLE_LENGTH
                    if gap_ahead < LANE_CHANGE_MIN_GAP or gap_behind < LANE_CHANGE_MIN_GAP:
                        continue
                    leader_idx = min(order, key=lambda i: (refs_by_agent[i] - self_ref) % reference_length)
                    cand_accel = _idm_accel(st["v"], gap_ahead, st["v"] - state[leader_idx]["v"], st["desired_v"])
                if cand_accel > best_accel:
                    best_lane, best_accel = cand_lane, cand_accel

            if best_lane is not None:
                new_offset = _lane_offset(direction, best_lane, lane_width)
                new_own_len = _lane_total_length(straight_length, corner_radius - new_offset)
                st["prev_offset"], st["prev_own_length"] = st["offset"], st["own_length"]
                st["u"] = st["u"] * (new_own_len / st["own_length"])
                st["lane"], st["offset"], st["own_length"] = best_lane, new_offset, new_own_len
                st["transition_elapsed"] = 0.0
                st["cooldown"] = LANE_CHANGE_COOLDOWN_S

        for agent_idx in range(num_agents):
            st = state[agent_idx]
            st["v"] = max(0.0, st["v"] + accels[agent_idx] * dt)
            st["u"] = (st["u"] + st["v"] * dt) % st["own_length"]

            # Reverse-direction agents traverse the same geometry backwards:
            # `u` still increases with travel progress (needed for IDM/gap
            # math above), but the physical arc-length position it maps to
            # runs the other way, so invert it per-lane before rendering.
            s_new = st["u"] if st["direction"] == "forward" else (st["own_length"] - st["u"]) % st["own_length"]
            pos_new = _lane_path_point(s_new, straight_length, corner_radius, st["offset"])
            if st["transition_elapsed"] is not None:
                st["transition_elapsed"] += dt
                alpha = min(st["transition_elapsed"] / LANE_CHANGE_TRANSITION_S, 1.0)
                alpha = alpha * alpha * (3 - 2 * alpha)  # smoothstep ease
                u_prev_equiv = st["u"] * (st["prev_own_length"] / st["own_length"])
                s_old = (
                    u_prev_equiv
                    if st["direction"] == "forward"
                    else (st["prev_own_length"] - u_prev_equiv) % st["prev_own_length"]
                )
                pos_old = _lane_path_point(s_old, straight_length, corner_radius, st["prev_offset"])
                x = (1 - alpha) * pos_old[0] + alpha * pos_new[0]
                y = (1 - alpha) * pos_old[1] + alpha * pos_new[1]
                if alpha >= 1.0:
                    st["transition_elapsed"] = None
            else:
                x, y = pos_new[0], pos_new[1]

            raw_xy[agent_idx].append((x, y))

    world_history: dict[str, np.ndarray] = {}
    for agent_idx in range(num_agents):
        xy = np.array(raw_xy[agent_idx], dtype=np.float64)
        vel = _central_diff(xy) / dt
        heading = np.arctan2(vel[:, 1], vel[:, 0])
        world_history[str(agent_idx)] = np.concatenate([xy, vel, heading[:, None]], axis=1).astype(np.float32)

    bg = _sample_stadium_polyline(straight_length, corner_radius)
    pts, hdg = bg[:, :2], bg[:, 2]
    normal = np.stack([-np.sin(hdg), np.cos(hdg)], axis=1)
    left = pts + half_road * normal
    right = pts - half_road * normal
    drivable_ring = np.concatenate([left, right[::-1]], axis=0)

    lane_centerlines = []
    for direction, n_lanes in (("forward", num_forward_lanes), ("reverse", num_reverse_lanes)):
        for lane_index in range(n_lanes):
            offset = _lane_offset(direction, lane_index, lane_width)
            lane_centerlines.extend(_chunk_polyline(pts + offset * normal))

    map_data = {"drivable_areas": [drivable_ring], "lane_centerlines": lane_centerlines}
    return world_history, map_data


def generate_synthetic_scenario(
    num_agents: int = 10,
    duration_s: float = 60.0,
    dt: float = TIMESTEP_SECONDS,
    straight_length: float = 150.0,
    corner_radius: float = 45.0,
    lane_width: float = LANE_WIDTH,
    num_forward_lanes: int = 2,
    num_reverse_lanes: int = 1,
    seed: int = 0,
) -> dict:
    """Runs `simulate_traffic` for the full duration and packages the result
    into the JSON schema `simulate.export_simulation_json` writes, so
    `scripts/build_simulation_viewer.py` consumes it unmodified.
    """
    num_steps = int(round(duration_s / dt))
    world_history, map_data = simulate_traffic(
        num_agents=num_agents,
        num_steps=num_steps,
        dt=dt,
        straight_length=straight_length,
        corner_radius=corner_radius,
        lane_width=lane_width,
        num_forward_lanes=num_forward_lanes,
        num_reverse_lanes=num_reverse_lanes,
        seed=seed,
    )
    focal_id = "0"
    return {
        "meta": {
            "scenario_id": f"synthetic-stadium-seed{seed}",
            "focal_id": focal_id,
            "num_obs": 0,
            "dt": dt,
        },
        "agents": {
            tid: {"frames": arr[:, [0, 1, 4]].round(3).tolist(), "is_focal": tid == focal_id}
            for tid, arr in world_history.items()
        },
        "ground_truth": {},  # nothing to compare against -- there's no ground truth, it's generated
        "map": {
            "drivable_areas": [a.round(3).tolist() for a in map_data["drivable_areas"]],
            "lane_centerlines": [c.round(3).tolist() for c in map_data["lane_centerlines"]],
        },
    }
