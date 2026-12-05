"use strict";

const byId = id => document.getElementById(id);
const run = JSON.parse(byId("run-data").textContent);
const canvas = byId("map");
const ctx = canvas.getContext("2d");
const timeline = byId("time");
const play = byId("play");
const signals = byId("signals");
const scenarioName = run.name.replaceAll("-", " ").replace(/^./, c => c.toUpperCase());
const view = { index: 0, sample: 0, animation: null, started: 0, cursors: [], readings: [] };
const selected = () => run.solutions[view.index].drive;
const samples = () => selected().times;
const endTime = () => samples().at(-1);
byId("map-name").textContent = scenarioName;
const reserves = [];
if (run.walls.length) reserves.push("Wall reserve " + run.wall_reserve + " m");
if (run.obstacles.length) reserves.push("Circle tracking allowance " + run.circle_tracking_reserve + " m");
byId("wall-reserve").textContent = reserves.join(" · ");

function sampleAt(time) {
  const times = samples();
  let low = 0, high = times.length - 1;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (times[mid] <= time) low = mid;
    else high = mid - 1;
  }
  return low;
}

const surface = getComputedStyle(document.documentElement);
const field = surface.getPropertyValue("--field").trim();
const route = surface.getPropertyValue("--route").trim();
const rrtColor = surface.getPropertyValue("--rrt").trim();
const failedColor = "#e99e91";

function drawMap() {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const density = window.devicePixelRatio || 1;
  if (!width || !height) return;
  if (canvas.width !== Math.round(width * density)) canvas.width = Math.round(width * density);
  if (canvas.height !== Math.round(height * density)) canvas.height = Math.round(height * density);
  ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.lineJoin = "round";
  const [xmin, xmax, ymin, ymax] = run.bounds;
  const scale = Math.min((width - 51) / (xmax - xmin), (height - 49) / (ymax - ymin));
  const plotWidth = (xmax - xmin) * scale, plotHeight = (ymax - ymin) * scale;
  const left = (width - plotWidth) / 2 + 5, top = (height - plotHeight) / 2 - 3;
  const right = left + plotWidth, bottom = top + plotHeight;
  const project = ([x, y]) => [left + (x - xmin) * scale, bottom - (y - ymin) * scale];
  function line(points, stroke, weight, dash = []) {
    ctx.beginPath();
    ctx.moveTo(...points[0]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(...points[i]);
    ctx.strokeStyle = stroke; ctx.lineWidth = weight; ctx.setLineDash(dash); ctx.stroke(); ctx.setLineDash([]);
  }
  function circle(x, y, radius, fill, stroke, weight = 1) {
    ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = weight; ctx.stroke(); }
  }
  const step = width < 410 ? 2 : 1;
  ctx.font = "11px -apple-system, system-ui, sans-serif"; ctx.fillStyle = "#b0c1c6";
  ctx.textAlign = "center";
  for (let x = Math.ceil(xmin / step) * step; x <= xmax; x += step) {
    const [px] = project([x, ymin]);
    line([[px, top], [px, bottom]], "#2b3d45", 1);
    ctx.fillText(x, px, bottom + 16);
  }
  ctx.textAlign = "right";
  for (let y = Math.ceil(ymin / step) * step; y <= ymax; y += step) {
    const [, py] = project([xmin, y]);
    line([[left, py], [right, py]], "#2b3d45", 1);
    ctx.fillText(y, left - 7, py + 3);
  }
  ctx.strokeStyle = "#465b62"; ctx.lineWidth = 1; ctx.strokeRect(left, top, plotWidth, plotHeight);
  ctx.textAlign = "left"; ctx.fillText("y (m)", left, top - 7);
  ctx.textAlign = "right"; ctx.fillText("x (m)", right, bottom + (width < 410 ? 27 : 26));
  ctx.save();
  ctx.beginPath(); ctx.rect(left, top, plotWidth, plotHeight); ctx.clip();
  const inset = (run.robot_radius + run.margin) * scale;
  const walls = run.walls.map(([x0, x1, y0, y1]) =>
    [...project([x0, y1]), (x1 - x0) * scale, (y1 - y0) * scale]);
  if (byId("buffers").checked) {
    ctx.setLineDash([3, 5]); ctx.strokeStyle = "#9cacae"; ctx.lineWidth = 1;
    ctx.strokeRect(left + inset, top + inset, plotWidth - 2 * inset, plotHeight - 2 * inset);
    for (const [x, y, r] of run.obstacles) circle(...project([x, y]), r * scale + inset, null, "#9cacae");
    for (const [x, y, w, h] of walls) {
      ctx.beginPath();
      ctx.roundRect(x - inset, y - inset, w + 2 * inset, h + 2 * inset, inset);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }
  ctx.fillStyle = "#3a4d54"; ctx.strokeStyle = "#74878b"; ctx.lineWidth = 1;
  for (const wall of walls) {
    ctx.fillRect(...wall);
    ctx.strokeRect(...wall);
  }
  for (const [x, y, r] of run.obstacles) {
    const [px, py] = project([x, y]), radius = r * scale;
    circle(px, py, radius, "#3a4d54", "#74878b");
    ctx.save(); ctx.clip();
    for (let d = -2 * radius; d <= 2 * radius; d += 8) {
      line([[px + d - radius, py + radius], [px + d + radius, py - radius]], "#52646b", 1);
    }
    ctx.restore();
  }
  const active = selected();
  const showReference = byId("references").checked;
  if (byId("direct-path").checked) line(run.direct_xy.map(project), "#d8dfe1", 1.5, [2, 5]);
  for (const [index, solution] of run.solutions.entries()) {
    const drive = solution.drive;
    if (!drive || (!drive.feasible && drive !== active)) continue;
    const color = drive.feasible ? (index === 0 ? route : rrtColor) : failedColor;
    if (showReference && drive === active) {
      const points = drive.waypoints.map(project);
      line(points, color, 1, [1, 4]);
      for (const [x, y] of points) circle(x, y, 3.2, field, color, 1.4);
    }
    const dash = drive.feasible ? (index === 0 ? [] : [7, 5]) : [3, 5];
    line(drive.states.map(project), color, drive === active ? 2.8 : 1.9, dash);
  }
  for (const [name, position] of [["Start", run.start], ["Goal", run.goal]]) {
    const [x, y] = project(position);
    circle(x, y, name === "Goal" ? 5 : 3.5, field, "#f1f5ef", 1.6);
    if (name === "Goal") circle(x, y, 1.8, "#f1f5ef");
  }
  const [x, y, heading] = active?.states[view.sample] ?? run.start;
  ctx.save(); ctx.translate(...project([x, y])); ctx.rotate(-heading);
  const radius = run.robot_radius * scale;
  const robotColor = !active ? "#e9f2ef" : active.feasible ? (view.index === 0 ? route : rrtColor) : failedColor;
  circle(0, 0, radius, "#193e43", robotColor, 1.7);
  ctx.fillStyle = robotColor;
  for (const side of [-1, 1]) ctx.fillRect(-radius * .43, side * radius * .70 - radius * .095, radius * .86, radius * .19);
  ctx.beginPath(); ctx.moveTo(radius * .58, 0); ctx.lineTo(-radius * .24, -radius * .31);
  ctx.lineTo(-radius * .24, radius * .31); ctx.fill();
  ctx.restore(); ctx.restore();
  ctx.textAlign = "center"; ctx.font = "550 12px -apple-system, system-ui, sans-serif";
  for (const [name, position] of [["Start", run.start], ["Goal", run.goal]]) {
    const [px, py] = project(position), labelY = py + run.robot_radius * scale + 15;
    ctx.strokeStyle = field; ctx.lineWidth = 3; ctx.strokeText(name, px, labelY);
    ctx.fillStyle = "#e9f2ef"; ctx.fillText(name, px, labelY);
  }
}

function showSample(index) {
  view.sample = index;
  timeline.value = index;
  const label = samples()[index].toFixed(2) + " / " + endTime().toFixed(2) + " s";
  timeline.setAttribute("aria-valuetext", label);
  byId("time-output").value = label;
  drawMap(); updateTelemetry();
}

function pause() {
  cancelAnimationFrame(view.animation);
  view.animation = null;
  play.dataset.playing = "false";
  byId("play-label").textContent = "Play";
}

function updateTelemetry() {
  const drive = selected();
  const i = view.sample;
  const [velocity, yaw, acceleration, distance] = drive.telemetry;
  const [left, right] = acceleration[Math.min(i, acceleration.length - 1)];
  const format = v => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
  const wheelValues = "L " + left.toFixed(1) + " / R " + right.toFixed(1);
  const values = [format(velocity[i]), format(yaw[i]), wheelValues, format(distance[i])];
  const shift = drive.times[i] / endTime() * view.axisWidth;
  for (const [axis, cursor] of view.cursors.entries()) {
    cursor.setAttribute("transform", "translate(" + shift + " 0)");
    view.readings[axis].textContent = values[axis];
  }
}

function selectSolution(index) {
  pause();
  const elapsed = selected()?.times[view.sample] ?? 0;
  view.index = index;
  const solution = run.solutions[index], drive = solution.drive;
  byId("method-" + index).checked = true;
  canvas.setAttribute("aria-label", scenarioName + " trajectories and " + solution.name + " robot pose");
  byId("telemetry-method").textContent = solution.name;
  signals.innerHTML = drive.figure;
  const svg = signals.querySelector("svg");
  view.axisWidth = Number(svg.dataset.x1) - Number(svg.dataset.x0);
  view.cursors = Array.from({length: 4}, (_, i) => svg.querySelector("#cursor-" + i));
  view.readings = Array.from({length: 4}, (_, i) => svg.querySelector("#readout-" + i + " text"));
  timeline.max = samples().length - 1;
  showSample(sampleAt(elapsed));
}

function showComparison() {
  for (const [index, solution] of run.solutions.entries()) {
    const drive = solution.drive;
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "replay";
    input.id = "method-" + index;
    input.disabled = !drive;
    input.addEventListener("change", () => selectSolution(index));
    const swatch = document.createElement("i");
    swatch.className = index === 0 ? "swatch" : "swatch rrt";
    if (drive && !drive.feasible) swatch.classList.add("failed");
    label.append(input, swatch, drive && !drive.feasible ? solution.name + " attempt" : solution.name);
    byId("methods").append(label);

    const row = document.createElement("tr"), name = document.createElement("th");
    name.scope = "row"; name.textContent = solution.name; row.append(name);
    function cell(value, digits, unit = "") {
      row.insertCell().textContent = value == null ? "—" : value.toFixed(digits) + unit;
    }
    cell(solution.planning_seconds, 4, " s");
    cell(drive?.completion, 2, " s");
    cell(drive?.distance, 2, " m");
    cell(drive?.clearance, 3, " m");
    cell(drive?.goal_error, 3, " m");
    cell(drive?.wheel_speed, 3, " rad/s");
    cell(drive ? Math.max(0, drive.waypoints.length - 2) : null, 0);
    const status = row.insertCell();
    status.dataset.ok = Boolean(drive?.feasible);
    status.textContent = solution.status;
    if (drive && !drive.feasible) status.title = drive.reason;
    byId("metrics").append(row);
  }
}

function animate(timestamp) {
  const elapsed = (timestamp - view.started) / 1000;
  const index = sampleAt(elapsed);
  if (index !== view.sample) showSample(index);
  if (elapsed < endTime()) view.animation = requestAnimationFrame(animate);
  else pause();
}

play.addEventListener("click", () => {
  if (view.animation !== null) { pause(); return; }
  if (view.sample === samples().length - 1) showSample(0);
  view.started = performance.now() - samples()[view.sample] * 1000;
  play.dataset.playing = "true";
  byId("play-label").textContent = "Pause";
  view.animation = requestAnimationFrame(animate);
});
timeline.addEventListener("input", () => { pause(); showSample(Number(timeline.value)); });

function seekChart(event) {
  const svg = signals.querySelector("svg");
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const fraction = Math.min(1, Math.max(0, (point.x - Number(svg.dataset.x0)) / view.axisWidth));
  pause();
  showSample(sampleAt(fraction * endTime()));
}
signals.addEventListener("pointerdown", event => {
  if (!event.isPrimary || event.button !== 0) return;
  signals.setPointerCapture(event.pointerId);
  seekChart(event);
});
signals.addEventListener("pointermove", event => {
  if (signals.hasPointerCapture(event.pointerId)) seekChart(event);
});
for (const id of ["direct-path", "references", "buffers"]) byId(id).addEventListener("change", drawMap);
showComparison();
const accepted = run.solutions.findIndex(solution => solution.drive?.feasible);
const firstDrive = accepted < 0 ? run.solutions.findIndex(solution => solution.drive) : accepted;
if (firstDrive >= 0) {
  selectSolution(firstDrive);
} else {
  play.disabled = timeline.disabled = true;
  byId("time-output").value = "No drive to replay";
  canvas.setAttribute("aria-label", scenarioName + " map");
}
new ResizeObserver(drawMap).observe(canvas);
