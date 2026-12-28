// Canvas plots. Colours come from the Okabe-Ito palette, readable with colour blindness.
export const COLOURS = ['#0072b2', '#d55e00', '#009e73', '#cc79a7', '#e69f00', '#56b4e9'];
export const REFERENCE = '#0072b2', COMPARISON = '#d55e00';
const GRID = '#dde3e6', TEXT = '#4a565c';

// Prepares a canvas for its size on screen and returns drawing helpers.
function start(canvas, { x: [x0, x1], y: [y0, y1], top = 12, below = 0 }) {
  // Canvases in a closed section have no size on screen but are still drawn, for the download.
  const w = canvas.clientWidth || 480, h = canvas.clientHeight || 280, dpr = devicePixelRatio || 1;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, w, h);
  ctx.font = '12px system-ui, sans-serif';
  const left = 46, right = w - 20, bottom = h - 34 - below; // `below`: space kept for a second panel
  return {
    ctx, left, right, top, bottom, width: w, height: h,
    X: v => left + (v - x0) / (x1 - x0) * (right - left),
    Y: v => bottom - (v - y0) / (y1 - y0) * (bottom - top),
  };
}

function yAxis({ ctx, left, right, Y }, ticks, format) {
  ctx.strokeStyle = GRID;
  ctx.lineWidth = 1;
  ctx.fillStyle = TEXT;
  ctx.textAlign = 'right';
  for (const v of ticks) {
    ctx.beginPath(); ctx.moveTo(left, Y(v)); ctx.lineTo(right, Y(v)); ctx.stroke();
    ctx.fillText(format(v), left - 6, Y(v) + 4);
  }
}

function xAxis({ ctx, left, right, bottom, height, X }, ticks, format, title) {
  ctx.fillStyle = TEXT;
  ctx.textAlign = 'center';
  for (const v of ticks) ctx.fillText(format(v), X(v), bottom + 16);
  ctx.fillText(title, (left + right) / 2, height - 4);
}

function line({ ctx, X, Y }, xs, ys, colour, dash = []) {
  ctx.strokeStyle = colour;
  ctx.setLineDash(dash);
  ctx.lineWidth = 2;
  ctx.beginPath();
  // A phase that passes 180 degrees reappears on the other side: do not join the two points.
  ys.forEach((y, i) => (i && Math.abs(y - ys[i - 1]) > 180 ? ctx.moveTo(X(xs[i]), Y(y)) : ctx.lineTo(X(xs[i]), Y(y))));
  ctx.stroke();
  ctx.setLineDash([]);
}

function ticksBetween(low, high, count) {
  const raw = (high - low) / count, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map(m => m * power).find(s => s >= raw);
  const ticks = [];
  for (let i = Math.ceil(low / step); i * step <= high + 1e-9; i++) ticks.push(i * step);
  return ticks;
}

// Angles over time. `range` holds the first and last selected index; the rest is greyed out.
export function drawAngles(canvas, { time, angles }, joints, range) {
  const measure = canvas.getContext('2d');
  measure.font = '12px system-ui, sans-serif';
  const labels = [];
  let x = 46, row = 0;
  for (const joint of joints) {
    const width = measure.measureText(joint).width + 14;
    if (x + width > canvas.clientWidth && x > 46) { x = 46; row++; }
    labels.push({ x, y: 12 + row * 15 });
    x += width;
  }
  const last = time.length - 1;
  const plot = start(canvas, { x: [time[0], time[last]], y: [0, 180], top: 26 + row * 15 });
  const { ctx, X, top, bottom, left, right } = plot;
  yAxis(plot, [0, 45, 90, 135, 180], v => `${v}°`);
  xAxis(plot, ticksBetween(time[0], time[last], 6), v => +v.toFixed(2), 'Time (s)');
  joints.forEach((joint, k) => {
    const colour = COLOURS[k % COLOURS.length];
    line(plot, time, angles[joint], colour, k >= COLOURS.length ? [6, 4] : []);
    ctx.fillStyle = colour;
    ctx.textAlign = 'left';
    ctx.fillText(joint, labels[k].x, labels[k].y);
  });
  ctx.fillStyle = 'rgba(235, 239, 241, .8)';
  const a = X(time[range[0]]), b = X(time[range[1]]);
  ctx.fillRect(left, top, a - left, bottom - top);
  ctx.fillRect(b, top, right - b, bottom - top);
  ctx.fillStyle = TEXT;
  for (const v of [a, b]) ctx.fillRect(v - 1, top, 2, bottom - top);
}

// JcvPCA: one group of bars per joint, one bar per component.
export function drawContributions(canvas, joints, rows) {
  const limit = Math.max(0.5, ...rows.flat().map(Math.abs)) * 1.1;
  const plot = start(canvas, { x: [0, joints.length], y: [-limit, limit], top: 26 });
  const { ctx, X, Y, left } = plot;
  yAxis(plot, ticksBetween(-limit, limit, 5), v => (v > 0 ? '+' : '') + v.toFixed(1));
  const slot = X(1) - X(0), bar = slot * 0.7 / rows.length;
  joints.forEach((joint, j) => {
    rows.forEach((row, i) => {
      ctx.fillStyle = COLOURS[i];
      ctx.fillRect(X(j) + slot * 0.15 + i * bar, Math.min(Y(0), Y(row[j])), bar - 2, Math.abs(Y(row[j]) - Y(0)));
    });
    ctx.fillStyle = TEXT;
    ctx.textAlign = 'center';
    joint.split(' ').forEach((word, i) => ctx.fillText(word, X(j + 0.5), plot.bottom + 14 + i * 14, slot));
  });
  ctx.fillStyle = TEXT;
  ctx.fillRect(left, Y(0), plot.right - left, 1);
  ctx.textAlign = 'left';
  let x = left;
  rows.forEach((_, i) => {
    ctx.fillStyle = COLOURS[i];
    ctx.fillText(`Component ${i + 1}`, x, 12);
    x += 90;
  });
}

const extent = values => values.reduce(([a, b], v) => [Math.min(a, v), Math.max(b, v)], [Infinity, -Infinity]);

function videoLegend({ ctx, left }) {
  ctx.textAlign = 'left';
  ctx.fillStyle = REFERENCE;
  ctx.fillText('Reference', left, 12);
  ctx.fillStyle = COMPARISON;
  ctx.fillText('Comparison', left + 70, 12);
}

// One joint angle against another; dots mark the start of each movement.
export function drawAngleAngle(canvas, [jointX, jointY], reference, comparison) {
  const pad = ([low, high]) => [low - 5, high + 5];
  const x = pad(extent([...reference[jointX], ...comparison[jointX]]));
  const y = pad(extent([...reference[jointY], ...comparison[jointY]]));
  const plot = start(canvas, { x, y, top: 26 });
  yAxis(plot, ticksBetween(...y, 5), v => `${+v.toFixed(1)}°`);
  xAxis(plot, ticksBetween(...x, 5), v => `${+v.toFixed(1)}°`, `${jointX} (vertical: ${jointY})`);
  for (const [angles, colour] of [[reference, REFERENCE], [comparison, COMPARISON]]) {
    line(plot, angles[jointX], angles[jointY], colour);
    plot.ctx.fillStyle = colour;
    plot.ctx.beginPath();
    plot.ctx.arc(plot.X(angles[jointX][0]), plot.Y(angles[jointY][0]), 5, 0, 7);
    plot.ctx.fill();
  }
  videoLegend(plot);
}

// Continuous relative phase of one joint pair in both videos, with the usual in-phase and out-of-phase zones.
export function drawCrp(canvas, percent, reference, comparison) {
  const plot = start(canvas, { x: [0, 100], y: [-180, 180], top: 26 });
  const { ctx, Y, left, right } = plot;
  for (const [low, high, colour] of [[-30, 30, '#e3eef6'], [150, 180, '#e2f3ed'], [-180, -150, '#e2f3ed']]) {
    ctx.fillStyle = colour;
    ctx.fillRect(left, Y(high), right - left, Y(low) - Y(high));
  }
  yAxis(plot, [-180, -90, 0, 90, 180], v => `${v}°`);
  xAxis(plot, [0, 25, 50, 75, 100], v => `${v}%`, 'Movement');
  line(plot, percent, reference, REFERENCE);
  line(plot, percent, comparison, COMPARISON);
  videoLegend(plot);
}

// JsvCRP of one joint pair: the two continuous relative phases, and below, the shortest angle between them.
export function drawPhases(canvas, percent, reference, comparison, difference) {
  const [low, high] = extent([...reference, ...comparison]);
  const plot = start(canvas, { x: [0, 100], y: [low - 10, high + 10], top: 26, below: 120 });
  const { ctx, X, left, height } = plot;
  yAxis(plot, ticksBetween(low - 10, high + 10, 5), v => `${v}°`);
  line(plot, percent, reference, REFERENCE);
  line(plot, percent, comparison, COMPARISON);
  videoLegend(plot);

  const top = plot.bottom + 34, bottom = height - 34;
  const panel = { ...plot, top, bottom, Y: v => bottom - v / 180 * (bottom - top) };
  ctx.fillStyle = TEXT;
  ctx.textAlign = 'left';
  ctx.fillText('Difference (shortest angle)', left, top - 8);
  yAxis(panel, [0, 90, 180], v => `${v}°`);
  xAxis(panel, [0, 25, 50, 75, 100], v => `${v}%`, 'Movement');
  ctx.fillStyle = 'rgba(120, 130, 136, .35)';
  ctx.beginPath();
  ctx.moveTo(X(percent[0]), bottom);
  difference.forEach((v, i) => ctx.lineTo(X(percent[i]), panel.Y(v)));
  ctx.lineTo(X(percent.at(-1)), bottom);
  ctx.fill();
  line(panel, percent, difference, TEXT);
}
