"""Procedurally generates a fully synthetic, multi-agent road scenario for
the interactive simulation viewer -- no Argoverse 2 data and no trained model
involved. Exists to work around a real limitation of the AV2-driven
simulation: a scenario's `log_map_archive` only covers the local area around
that scenario's original recording (a few hundred meters), so a 60s
closed-loop rollout can drive agents past the edge of the mapped area (see
README). Here the road is a closed loop generated to exactly the size we
choose, so agents can never drive off the map -- they just loop.

The output matches the JSON schema `simulate.export_simulation_json` writes
(`meta`/`agents`/`ground_truth`/`map`), so `scripts/build_simulation_viewer.py`
consumes it unmodified.
"""

import numpy as np

TIMESTEP_SECONDS = 0.1
VEHICLE_LENGTH = 4.5
LANE_WIDTH = 3.5
ROAD_MARGIN = 1.0  # extra half-width beyond the outer lane edge, for drivable-area fill

# IDM (Intelligent Driver Model) car-following parameters, chosen well inside
# the MAX_ACCEL / MAX_LATERAL_ACCEL bounds in losses.py (4.0 m/s^2 each) so
# the generated trajectories are always kinematically plausible by
# construction rather than needing to be checked/clipped after the fact.
IDM_MAX_ACCEL = 1.5  # m/s^2
IDM_COMFORT_DECEL = 2.0  # m/s^2
IDM_MIN_GAP = 5.0  # m
IDM_TIME_HEADWAY = 1.5  # s


def stadium_total_length(straight_length: float, corner_radius: float) -> float:
    return 2 * straight_length + 2 * np.pi * corner_radius


def _path_point(s: float, straight_length: float, corner_radius: float) -> tuple[float, float, float]:
    """Exact closed-form position/heading at arc length `s` along a closed,
    counter-clockwise "stadium" (rounded-rectangle) centerline: a bottom
    straight, a right semicircle, a top straight, a left semicircle.

    Deliberately analytic rather than sampled-and-snapped: agent kinematics
    are derived from these positions via double finite-differencing
    (trajectory_kinematics), which amplifies any position quantization noise
    into spurious acceleration -- an earlier sampled/nearest-neighbor version
    of this function introduced exactly that (~0.5m position jitter turning
    into 50+ m/s^2 "acceleration").
    """
    L, R = straight_length, corner_radius
    total = stadium_total_length(L, R)
    s = s % total
    arc = np.pi * R

    if s < L:
        return s, -R, 0.0
    s -= L
    if s < arc:
        angle = -np.pi / 2 + s / R
        return L + R * np.cos(angle), R * np.sin(angle), angle + np.pi / 2
    s -= arc
    if s < L:
        return L - s, R, np.pi
    s -= L
    angle = np.pi / 2 + s / R
    return R * np.cos(angle), R * np.sin(angle), angle + np.pi / 2


def _sample_stadium_polyline(straight_length: float, corner_radius: float, ds: float = 1.0) -> np.ndarray:
    """Dense sample of the centerline for drawing the static map background
    only (not used for any agent kinematics, so its resolution doesn't
    matter the way it would for double-differenced quantities)."""
    total = stadium_total_length(straight_length, corner_radius)
    n = max(int(total / ds), 3)
    s_vals = np.linspace(0.0, total, n, endpoint=False)
    pts_hdg = [_path_point(float(s), straight_length, corner_radius) for s in s_vals]
    arr = np.array(pts_hdg, dtype=np.float64)
    return arr  # (N, 3): x, y, heading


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


def generate_synthetic_scenario(
    num_agents: int = 8,
    duration_s: float = 60.0,
    dt: float = TIMESTEP_SECONDS,
    straight_length: float = 150.0,
    corner_radius: float = 45.0,
    lane_width: float = LANE_WIDTH,
    seed: int = 0,
) -> dict:
    """Generates a two-lane (opposite-direction) oval road and drives
    `num_agents` vehicles around it via IDM car-following for `duration_s`
    seconds. Returns a dict matching the interactive viewer's JSON schema.

    corner_radius default (45m) and the desired-speed range below are chosen
    so that v^2 / corner_radius stays under MAX_LATERAL_ACCEL (4.0 m/s^2)
    even at the fastest agent's cruise speed, with margin.
    """
    rng = np.random.default_rng(seed)
    total_length = stadium_total_length(straight_length, corner_radius)
    num_steps = int(round(duration_s / dt))
    half_lane = lane_width / 2
    half_road = lane_width + ROAD_MARGIN

    lanes = ["A", "B"]  # A = forward (increasing arc length), B = reverse
    agent_lane = [lanes[i % 2] for i in range(num_agents)]
    lane_agents = {lane: [i for i, ln in enumerate(agent_lane) if ln == lane] for lane in lanes}

    state = {}
    for lane, idxs in lane_agents.items():
        n = len(idxs)
        for j, agent_idx in enumerate(idxs):
            desired_v = float(rng.uniform(8.0, 11.0))
            state[agent_idx] = {
                "u": float((j / n) * total_length + rng.uniform(-5.0, 5.0)) % total_length,
                "v": desired_v * float(rng.uniform(0.85, 1.0)),
                "desired_v": desired_v,
            }

    frames: dict[int, list[list[float]]] = {i: [] for i in range(num_agents)}

    for _ in range(num_steps):
        lane_order = {lane: sorted(idxs, key=lambda i: state[i]["u"]) for lane, idxs in lane_agents.items()}
        accels = {}
        for lane, order in lane_order.items():
            n = len(order)
            for k, agent_idx in enumerate(order):
                if n == 1:
                    accels[agent_idx] = IDM_MAX_ACCEL * (1 - (state[agent_idx]["v"] / state[agent_idx]["desired_v"]) ** 4)
                    continue
                leader_idx = order[(k + 1) % n]
                gap = (state[leader_idx]["u"] - state[agent_idx]["u"]) % total_length - VEHICLE_LENGTH
                delta_v = state[agent_idx]["v"] - state[leader_idx]["v"]
                accels[agent_idx] = _idm_accel(state[agent_idx]["v"], gap, delta_v, state[agent_idx]["desired_v"])

        for agent_idx in range(num_agents):
            st = state[agent_idx]
            st["v"] = max(0.0, st["v"] + accels[agent_idx] * dt)
            st["u"] = (st["u"] + st["v"] * dt) % total_length

            lane = agent_lane[agent_idx]
            if lane == "A":
                s = st["u"]
                offset, heading_flip = half_lane, 0.0
            else:
                s = (total_length - st["u"]) % total_length
                offset, heading_flip = -half_lane, np.pi

            x, y, path_heading = _path_point(s, straight_length, corner_radius)
            nx, ny = -np.sin(path_heading), np.cos(path_heading)
            frames[agent_idx].append(
                [round(x + offset * nx, 3), round(y + offset * ny, 3), round(path_heading + heading_flip, 3)]
            )

    bg = _sample_stadium_polyline(straight_length, corner_radius)
    pts, hdg = bg[:, :2], bg[:, 2]
    normal = np.stack([-np.sin(hdg), np.cos(hdg)], axis=1)
    left = pts + half_road * normal
    right = pts - half_road * normal
    drivable_ring = np.concatenate([left, right[::-1]], axis=0)
    lane_a_centerline = pts + half_lane * normal
    lane_b_centerline = pts - half_lane * normal

    focal_id = "0"
    return {
        "meta": {
            "scenario_id": f"synthetic-stadium-seed{seed}",
            "focal_id": focal_id,
            "num_obs": 0,
            "dt": dt,
        },
        "agents": {
            str(i): {"frames": frames[i], "is_focal": str(i) == focal_id} for i in range(num_agents)
        },
        "ground_truth": {},  # nothing to compare against -- there's no ground truth, it's generated
        "map": {
            "drivable_areas": [drivable_ring.round(3).tolist()],
            "lane_centerlines": [lane_a_centerline.round(3).tolist(), lane_b_centerline.round(3).tolist()],
        },
    }
