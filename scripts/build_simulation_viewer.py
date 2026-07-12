"""Builds a self-contained, interactive HTML viewer from a simulation JSON
export (see `trajectory_planner.simulate --export-json`).

Unlike the GIF renderer, this lets you actually pan/zoom/scrub through the
rollout -- necessary once it runs long enough (e.g. 60s) that a single fixed
camera frame can't sensibly show both the start and end of the trip.

Usage:
    uv run python scripts/build_simulation_viewer.py outputs/sim.json outputs/sim.html
"""

import argparse
import json
from pathlib import Path

HTML_TEMPLATE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Closed-loop simulation viewer</title>
<style>
  :root {
    --bg: #f4f6f9; --surface: #ffffff; --surface-alt: #eceff4;
    --text: #12151c; --text-dim: #5b6472; --accent: #0077b8;
    --accent-soft: #0077b81a; --border: #dde2ea;
    --mono: ui-monospace, "SF Mono", "Cascadia Code", Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --road: #dfe3e8; --road-fill: #eef1f4;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --bg: #0b0e13; --surface: #131720; --surface-alt: #1a1f2b;
      --text: #e8ecf1; --text-dim: #8b93a3; --accent: #5ec9ff;
      --accent-soft: #5ec9ff1a; --border: #232838;
      --road: #262c38; --road-fill: #1c212b;
    }
  }
  :root[data-theme="dark"] {
    --bg: #0b0e13; --surface: #131720; --surface-alt: #1a1f2b;
    --text: #e8ecf1; --text-dim: #8b93a3; --accent: #5ec9ff;
    --accent-soft: #5ec9ff1a; --border: #232838;
    --road: #262c38; --road-fill: #1c212b;
  }

  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans);
    height: 100vh; display: flex; flex-direction: column;
  }
  header {
    padding: 12px 18px; border-bottom: 1px solid var(--border);
    display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap;
  }
  header h1 { font-size: 15px; margin: 0; font-weight: 650; }
  header .meta {
    font-family: var(--mono); font-size: 12px; color: var(--text-dim);
  }
  .stage { position: relative; flex: 1; min-height: 0; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; }
  canvas.dragging { cursor: grabbing; }

  .hud {
    position: absolute; top: 12px; left: 12px; padding: 8px 12px;
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    font-family: var(--mono); font-size: 12.5px; color: var(--text);
    font-variant-numeric: tabular-nums;
  }
  .hud .phase { color: var(--accent); }

  .controls {
    display: flex; align-items: center; gap: 10px; padding: 10px 14px;
    border-top: 1px solid var(--border); background: var(--surface); flex-wrap: wrap;
  }
  button {
    font-family: var(--sans); font-size: 13px; padding: 6px 12px; border-radius: 8px;
    border: 1px solid var(--border); background: var(--surface-alt); color: var(--text);
    cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
  input[type="range"] { flex: 1; accent-color: var(--accent); min-width: 120px; }
  label {
    display: flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--text-dim);
    user-select: none; cursor: pointer;
  }
  .speed-group, .zoom-group { display: flex; gap: 4px; }
  .legend {
    font-family: var(--mono); font-size: 11px; color: var(--text-dim);
    padding: 0 14px 10px; display: flex; gap: 16px; flex-wrap: wrap;
  }
</style>
</head>
<body>
  <header>
    <h1>Closed-loop simulation</h1>
    <span class="meta" id="scenario-label"></span>
  </header>
  <div class="stage">
    <canvas id="canvas"></canvas>
    <div class="hud" id="hud"></div>
  </div>
  <div class="controls">
    <button id="play-btn">Pause</button>
    <input type="range" id="scrub" min="0" value="0" step="1">
    <div class="zoom-group">
      <button id="zoom-out">&minus;</button>
      <button id="zoom-in">+</button>
    </div>
    <div class="speed-group">
      <button data-speed="1" class="active">1x</button>
      <button data-speed="2">2x</button>
      <button data-speed="4">4x</button>
    </div>
    <label><input type="checkbox" id="follow-toggle" checked> follow focal vehicle</label>
    <button id="reset-view-btn">Reset view</button>
  </div>
  <div class="legend" id="legend"></div>

<script>
const DATA = __SIMULATION_DATA__;

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const hud = document.getElementById('hud');
const scrub = document.getElementById('scrub');
const playBtn = document.getElementById('play-btn');
const followToggle = document.getElementById('follow-toggle');
const legend = document.getElementById('legend');

document.getElementById('scenario-label').textContent =
  `scenario ${DATA.meta.scenario_id.slice(0, 8)} · focal ${DATA.meta.focal_id}`;

// Object.keys() reorders numeric-looking string keys (common for track ids)
// ahead of non-numeric ones, regardless of insertion order -- pin the focal
// agent first explicitly so its color/legend position is stable.
const agentIds = [
  DATA.meta.focal_id,
  ...Object.keys(DATA.agents).filter(id => id !== DATA.meta.focal_id),
];
const totalFrames = DATA.agents[agentIds[0]].frames.length;
const numObs = DATA.meta.num_obs;
const dt = DATA.meta.dt;

const PALETTE = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f', '#edc948', '#b07aa1', '#ff9da7'];
const colorOf = {};
agentIds.forEach((tid, i) => { colorOf[tid] = PALETTE[i % PALETTE.length]; });

legend.innerHTML = agentIds.map(tid =>
  `<span style="color:${colorOf[tid]}">■</span> ${tid === DATA.meta.focal_id ? tid + ' (focal)' : tid}`
).join(' &nbsp; ');

let camera = { x: DATA.agents[DATA.meta.focal_id].frames[0][0], y: DATA.agents[DATA.meta.focal_id].frames[0][1], scale: 8 };
let currentFrame = numObs; // start right where the closed loop takes over
let playing = true;
let speed = 1;
let dragging = false;
let dragStart = null;
let cameraStart = null;

function resizeCanvas() {
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width * devicePixelRatio;
  canvas.height = rect.height * devicePixelRatio;
  canvas.style.width = rect.width + 'px';
  canvas.style.height = rect.height + 'px';
}
window.addEventListener('resize', resizeCanvas);
resizeCanvas();

function worldToScreen(wx, wy) {
  return {
    x: (wx - camera.x) * camera.scale + canvas.width / 2,
    y: canvas.height / 2 - (wy - camera.y) * camera.scale,
  };
}
function screenToWorld(sx, sy) {
  return {
    x: camera.x + (sx - canvas.width / 2) / camera.scale,
    y: camera.y - (sy - canvas.height / 2) / camera.scale,
  };
}

function drawPolygonWorld(points, fillStyle) {
  if (points.length < 3) return;
  ctx.beginPath();
  points.forEach((p, i) => {
    const s = worldToScreen(p[0], p[1]);
    if (i === 0) ctx.moveTo(s.x, s.y); else ctx.lineTo(s.x, s.y);
  });
  ctx.closePath();
  ctx.fillStyle = fillStyle;
  ctx.fill();
}
function drawPolylineWorld(points, strokeStyle, lineWidth, dash) {
  if (points.length < 2) return;
  ctx.beginPath();
  points.forEach((p, i) => {
    const s = worldToScreen(p[0], p[1]);
    if (i === 0) ctx.moveTo(s.x, s.y); else ctx.lineTo(s.x, s.y);
  });
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.setLineDash(dash || []);
  ctx.stroke();
  ctx.setLineDash([]);
}

const VEHICLE_LENGTH = 4.5, VEHICLE_WIDTH = 2.0;
function vehicleCorners(cx, cy, heading) {
  const c = Math.cos(heading), s = Math.sin(heading);
  const local = [
    [VEHICLE_LENGTH / 2, VEHICLE_WIDTH / 2], [VEHICLE_LENGTH / 2, -VEHICLE_WIDTH / 2],
    [-VEHICLE_LENGTH / 2, -VEHICLE_WIDTH / 2], [-VEHICLE_LENGTH / 2, VEHICLE_WIDTH / 2],
  ];
  return local.map(([lx, ly]) => [cx + lx * c - ly * s, cy + lx * s + ly * c]);
}

const rootStyle = getComputedStyle(document.documentElement);
function cssVar(name) { return rootStyle.getPropertyValue(name).trim(); }

function render() {
  const bg = cssVar('--bg');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  DATA.map.drivable_areas.forEach(area => drawPolygonWorld(area, cssVar('--road-fill')));
  DATA.map.lane_centerlines.forEach(cl => drawPolylineWorld(cl, cssVar('--road'), 2, [6, 6]));

  const frame = Math.min(Math.floor(currentFrame), totalFrames - 1);

  for (const tid of agentIds) {
    const gt = DATA.ground_truth[tid];
    if (gt && frame >= numObs) {
      const k = Math.min(frame - numObs, gt.length - 1);
      drawPolylineWorld(gt.slice(0, k + 1), colorOf[tid], 1.5, [4, 4]);
    }
  }

  const TRAIL = 20;
  for (const tid of agentIds) {
    const frames = DATA.agents[tid].frames;
    const start = Math.max(0, frame - TRAIL);
    const trail = frames.slice(start, frame + 1).map(f => [f[0], f[1]]);
    drawPolylineWorld(trail, colorOf[tid], 1.5, []);
  }

  for (const tid of agentIds) {
    const [x, y, heading] = DATA.agents[tid].frames[frame];
    const corners = vehicleCorners(x, y, heading).map(([wx, wy]) => worldToScreen(wx, wy));
    ctx.beginPath();
    corners.forEach((p, i) => { if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y); });
    ctx.closePath();
    ctx.fillStyle = colorOf[tid];
    ctx.fill();
    ctx.strokeStyle = tid === DATA.meta.focal_id ? cssVar('--text') : 'rgba(0,0,0,0.3)';
    ctx.lineWidth = tid === DATA.meta.focal_id ? 2 : 1;
    ctx.stroke();
  }

  const t = (frame * dt).toFixed(1);
  const totalT = ((totalFrames - 1) * dt).toFixed(1);
  const phase = frame < numObs ? 'replaying real history' : 'closed-loop rollout';
  hud.innerHTML = `${t}s / ${totalT}s &mdash; <span class="phase">${phase}</span>`;
  scrub.value = frame;
}

function step(deltaFrames) {
  currentFrame = Math.max(0, Math.min(totalFrames - 1, currentFrame + deltaFrames));
  if (followToggle.checked) {
    const [fx, fy] = DATA.agents[DATA.meta.focal_id].frames[Math.floor(currentFrame)];
    camera.x = fx; camera.y = fy;
  }
  render();
}

let lastTime = null;
function loop(t) {
  if (lastTime === null) lastTime = t;
  const elapsed = (t - lastTime) / 1000;
  lastTime = t;
  if (playing) {
    step((elapsed / dt) * speed);
    if (currentFrame >= totalFrames - 1) playing = false, playBtn.textContent = 'Play';
  }
  requestAnimationFrame(loop);
}

playBtn.addEventListener('click', () => {
  playing = !playing;
  playBtn.textContent = playing ? 'Pause' : 'Play';
  if (playing && currentFrame >= totalFrames - 1) currentFrame = 0;
});

scrub.max = totalFrames - 1;
scrub.addEventListener('input', () => {
  currentFrame = Number(scrub.value);
  playing = false;
  playBtn.textContent = 'Play';
  if (followToggle.checked) {
    const [fx, fy] = DATA.agents[DATA.meta.focal_id].frames[Math.floor(currentFrame)];
    camera.x = fx; camera.y = fy;
  }
  render();
});

document.querySelectorAll('.speed-group button').forEach(btn => {
  btn.addEventListener('click', () => {
    speed = Number(btn.dataset.speed);
    document.querySelectorAll('.speed-group button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
  });
});

function zoomBy(factor, anchorScreen) {
  const before = screenToWorld(anchorScreen.x, anchorScreen.y);
  camera.scale = Math.max(0.5, Math.min(60, camera.scale * factor));
  const after = screenToWorld(anchorScreen.x, anchorScreen.y);
  camera.x += before.x - after.x;
  camera.y += before.y - after.y;
  render();
}
document.getElementById('zoom-in').addEventListener('click', () =>
  zoomBy(1.3, { x: canvas.width / 2, y: canvas.height / 2 }));
document.getElementById('zoom-out').addEventListener('click', () =>
  zoomBy(1 / 1.3, { x: canvas.width / 2, y: canvas.height / 2 }));

canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const anchor = { x: (e.clientX - rect.left) * devicePixelRatio, y: (e.clientY - rect.top) * devicePixelRatio };
  zoomBy(Math.pow(1.1, -e.deltaY / 100), anchor);
}, { passive: false });

canvas.addEventListener('pointerdown', (e) => {
  dragging = true;
  canvas.classList.add('dragging');
  dragStart = { x: e.clientX, y: e.clientY };
  cameraStart = { x: camera.x, y: camera.y };
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  followToggle.checked = false;
  const dxScreen = (e.clientX - dragStart.x) * devicePixelRatio;
  const dyScreen = (e.clientY - dragStart.y) * devicePixelRatio;
  camera.x = cameraStart.x - dxScreen / camera.scale;
  camera.y = cameraStart.y + dyScreen / camera.scale;
  render();
});
window.addEventListener('pointerup', () => { dragging = false; canvas.classList.remove('dragging'); });

document.getElementById('reset-view-btn').addEventListener('click', () => {
  camera.scale = 8;
  followToggle.checked = true;
  const [fx, fy] = DATA.agents[DATA.meta.focal_id].frames[Math.floor(currentFrame)];
  camera.x = fx; camera.y = fy;
  render();
});

render();
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def build_viewer(json_path: Path, out_path: Path) -> None:
    with open(json_path) as f:
        data = json.load(f)
    blob = json.dumps(data).replace("</script>", "<\\/script>")
    html = HTML_TEMPLATE.replace("__SIMULATION_DATA__", blob)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(html)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_path", type=Path)
    parser.add_argument("out_path", type=Path)
    args = parser.parse_args()
    build_viewer(args.json_path, args.out_path)
    print(f"saved {args.out_path}")


if __name__ == "__main__":
    main()
