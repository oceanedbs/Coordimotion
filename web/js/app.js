import { extractPose } from './pose.js';
import { loadPython, computeAngles, compare } from './python.js';
import { drawAngles, drawContributions, drawPhases, drawAngleAngle, drawCrp } from './plots.js';
import { openCamera } from './record.js';
import { buildZip, download } from './export.js';

const $ = id => document.getElementById(id);
const BONES = [[11,12],[11,13],[13,15],[15,19],[12,14],[14,16],[16,20],[11,23],[12,24],[23,24],
  [23,25],[25,27],[27,31],[24,26],[26,28],[28,32]];
const ERRORS = {
  unreadable: 'This video could not be read. Try an MP4, MOV or WebM file.',
  browser: 'This browser is too old to read videos frame by frame. Please update it.',
  'no-camera': 'This browser cannot record video. Load a video file instead.',
  NotAllowedError: 'Camera access was refused. Allow it in the browser settings, or load a video file.',
  NotFoundError: 'No camera was found. Load a video file instead.',
};
const CONTRIBUTION_THRESHOLD = 0.13; // JcvPCA, from the desktop app
const EXAMPLES = ['video1', 'video2', 'video3']; // in web/examples, each with a .mp4 and a .jpg
const PREVIEW_HEIGHT = 480;
const MIN_SECONDS = 0.5; // shortest selection
const delegate = new URLSearchParams(location.search).get('delegate') === 'GPU' ? 'GPU' : 'CPU';

// One entry per video: its page elements, and after processing
// data = { name, pose, result, previews, range, adjusted, delegate }.
const slots = ['reference', 'comparison'].map(id => {
  const root = $(id), find = name => root.querySelector(`.${name}`);
  return { id, data: null, camera: null, file: find('file'), record: find('record'), stop: find('stop'),
    cancel: find('cancel'), keep: find('keep'), examples: find('examples'), status: find('status'), progress: find('progress'),
    live: find('live'), view: find('view'), output: find('output'), plot: find('plot'),
    from: find('from'), to: find('to'), selection: find('selection') };
});
let results = null, busy = false;
let figures = []; // of the current results: { name, canvas, draw }

function say(element, text, isError = false) {
  element.textContent = text;
  element.classList.toggle('error', isError);
}

const explain = error => ERRORS[error.name === 'EncodingError' ? 'unreadable' : error.message] ?? ERRORS[error.name]
  ?? (String(error.message).includes('too few frames')
    ? 'A person was not visible in enough of the video. Try one showing the whole body.'
    : 'Something went wrong. Check your internet connection and try again.');

const selected = () => [...$('joints').querySelectorAll('input:checked')].map(i => i.value);

// ---- Video processing ----

function drawFrame(view, image, landmarks) {
  const scale = Math.min(1, PREVIEW_HEIGHT / image.height);
  view.width = Math.round(image.width * scale);
  view.height = Math.round(image.height * scale);
  // Read back for every frame: keep it in memory, not on the GPU, which can also lose its content.
  const ctx = view.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(image, 0, 0, view.width, view.height);
  if (!landmarks) return;
  const xy = i => [landmarks[i].x * view.width, landmarks[i].y * view.height];
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#00e5ff';
  ctx.fillStyle = '#ffb000';
  for (const [a, b] of BONES) {
    ctx.beginPath(); ctx.moveTo(...xy(a)); ctx.lineTo(...xy(b)); ctx.stroke();
  }
  for (const i of new Set(BONES.flat())) {
    ctx.beginPath(); ctx.arc(...xy(i), 3, 0, 7); ctx.fill();
  }
}

function setBusy(value) {
  busy = value;
  for (const s of slots) { // one video at a time
    for (const control of [s.file, s.record, ...s.examples.querySelectorAll('button')]) control.disabled = value;
  }
  updateSettings();
}

async function processVideo(slot, file) {
  slot.data = null;
  slot.output.hidden = slot.view.hidden = true;
  slot.progress.value = 0;
  slot.progress.hidden = false;
  setBusy(true);
  try {
    loadPython().catch(() => {}); // downloads while the video is processed; errors resurface below
    say(slot.status, 'Loading… (longer the first time)');
    const previews = [];
    const pose = await extractPose(file, {
      delegate,
      onFrame: (image, frame, done) => {
        drawFrame(slot.view, image, frame.image);
        previews.push(new Promise(r => slot.view.toBlob(r, 'image/jpeg', 0.8)));
        slot.view.hidden = false;
        slot.progress.value = done;
        say(slot.status, `Detecting movement… ${Math.round(done * 100)}%`);
      },
    });
    say(slot.status, 'Computing joint angles…');
    const result = await computeAngles(pose.frames.map(f => f.time),
      pose.frames.map(f => f.world && f.world.map(p => [p.x, p.y, p.z])));
    slot.data = { name: file.name, pose, result, previews, delegate, adjusted: false,
      range: [0, result.time.length - 1] };
    $('settings').hidden = slot.output.hidden = false;
    showJoints(Object.keys(result.angles));
    slot.from.max = slot.to.max = result.time.length - 1;
    detectStart(slot);
    const missing = result.missing ? ` No person was found in ${result.missing} frames.` : '';
    say(slot.status, `${file.name}: ${pose.frames.length} frames at ${result.fs.toFixed(1)} frames/s.${missing}`);
  } catch (error) {
    console.error(error);
    slot.view.hidden = true;
    say(slot.status, explain(error), true);
  } finally {
    slot.progress.hidden = true;
    setBusy(false);
  }
}

// ---- Example videos ----

function showExamples(slot) {
  slot.examples.setAttribute('aria-label', `Example videos for the ${slot.id}`);
  EXAMPLES.forEach((name, i) => {
    const button = document.createElement('button'), image = document.createElement('img');
    button.className = 'example';
    Object.assign(image, { src: `examples/${name}.jpg`, alt: `Example ${i + 1}`, width: 54, height: 96 });
    button.append(image);
    button.addEventListener('click', () => loadExample(slot, name));
    slot.examples.append(button);
  });
}

async function loadExample(slot, name) {
  let file = null;
  setBusy(true);
  say(slot.status, 'Downloading the example…');
  try {
    const response = await fetch(`examples/${name}.mp4`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    file = new File([await response.blob()], `${name}.mp4`, { type: 'video/mp4' });
  } catch (error) {
    console.error(error);
    say(slot.status, explain(error), true);
  } finally {
    setBusy(false);
  }
  if (!file) return;
  slot.keep.hidden = true;
  await processVideo(slot, file);
}

// ---- Start and end of the movement ----

// Like the desktop app: the movement starts when the fastest joint first passes 20 % of its top speed.
function detectStart(slot) {
  const { result, adjusted } = slot.data, joints = selected();
  if (!adjusted && joints.length) {
    const speeds = joints.map(j => result.angles[j].map((a, i, all) => (i ? Math.abs(a - all[i - 1]) : 0)));
    const peaks = speeds.map(s => s.reduce((a, b) => Math.max(a, b)));
    const top = Math.max(...peaks), last = result.time.length - 1;
    const found = speeds[peaks.indexOf(top)].findIndex(v => v > 0.2 * top);
    slot.data.range = [Math.max(0, Math.min(found, last - minLength(slot))), last];
  }
  showSelection(slot);
  showPreview(slot, result.time[slot.data.range[0]]);
}

const minLength = slot => Math.min(slot.data.result.time.length - 1, Math.ceil(MIN_SECONDS * slot.data.result.fs));

function showSelection(slot) {
  const { result, range } = slot.data;
  slot.from.value = range[0];
  slot.to.value = range[1];
  const seconds = i => `${result.time[i].toFixed(2)} s`;
  slot.from.setAttribute('aria-valuetext', seconds(range[0]));
  slot.to.setAttribute('aria-valuetext', seconds(range[1]));
  slot.selection.textContent = `Movement from ${seconds(range[0])} to ${seconds(range[1])}`;
  drawAngles(slot.plot, result, selected(), range);
}

function moveSelection(slot, end) {
  const { range, result } = slot.data, gap = minLength(slot);
  if (end === 0) range[0] = Math.min(Number(slot.from.value), range[1] - gap);
  else range[1] = Math.max(Number(slot.to.value), range[0] + gap);
  slot.data.adjusted = true;
  showSelection(slot);
  showPreview(slot, result.time[range[end]]);
  updateSettings();
}

async function showPreview(slot, time) {
  const { pose, previews } = slot.data;
  let best = 0;
  pose.frames.forEach((f, i) => { if (Math.abs(f.time - time) < Math.abs(pose.frames[best].time - time)) best = i; });
  const request = slot.request = {};
  const blob = await previews[best];
  if (!blob) return;
  const bitmap = await createImageBitmap(blob);
  if (slot.request === request && slot.data) slot.view.getContext('2d').drawImage(bitmap, 0, 0); // skip outdated
  bitmap.close();
}

// ---- Camera ----

async function startCamera(slot) {
  setBusy(true);
  slot.live.hidden = false;
  slot.view.hidden = slot.output.hidden = slot.keep.hidden = true;
  slot.data = null;
  updateSettings();
  let file = null;
  try {
    say(slot.status, 'Opening the camera…');
    slot.camera = await openCamera(slot.live);
    slot.stop.hidden = slot.cancel.hidden = false;
    slot.stop.disabled = true;
    file = await slot.camera.record(text => {
      say(slot.status, text);
      slot.stop.disabled = !text.startsWith('Recording');
    });
    if (!file) say(slot.status, 'Recording cancelled.');
  } catch (error) {
    console.error(error);
    say(slot.status, explain(error), true);
  } finally {
    slot.camera?.close();
    slot.camera = null;
    slot.live.hidden = slot.stop.hidden = slot.cancel.hidden = true;
    setBusy(false);
  }
  if (file) {
    slot.keep.hidden = false;
    slot.keep.onclick = () => download(file, file.name);
    await processVideo(slot, file);
  }
}

// ---- Settings ----

function showJoints(joints) {
  const box = $('joints');
  if (box.querySelector('input')) return;
  const initial = ['Right Shoulder', 'Right Elbow', 'Right Wrist'];
  for (const joint of joints) {
    const label = document.createElement('label'), input = document.createElement('input');
    Object.assign(input, { type: 'checkbox', value: joint, checked: initial.includes(joint) });
    label.append(input, ` ${joint}`);
    box.append(label);
  }
}

function updateSettings() {
  const count = selected().length, dof = $('dof'), current = Number(dof.value) || 2;
  const max = Math.min(5, count), waiting = slots.some(s => !s.data);
  dof.replaceChildren(...Array.from({ length: max }, (_, i) => new Option(i + 1, i + 1)));
  if (max) dof.value = Math.min(current, max);
  $('compare').disabled = busy || waiting || count < 2;
  say($('message'), waiting ? 'Add both videos to compare them.' : count < 2 ? 'Choose at least two joints.' : '');
  results = null; // they no longer match the settings
  $('results').hidden = true;
}

// ---- Results ----

function fillTable(table, header, rows) {
  while (table.rows.length) table.deleteRow(0); // keeps the caption
  [header, ...rows].forEach((cells, r) => {
    const row = table.insertRow();
    cells.forEach((text, i) => {
      const cell = document.createElement(r === 0 || i === 0 ? 'th' : 'td');
      cell.textContent = text;
      row.append(cell);
    });
  });
}

function summarize({ joints, jcvpca, jsvcrp }) {
  const names = test => joints.filter((_, i) => test(jcvpca[0][i])).join(', ');
  const more = names(v => v > CONTRIBUTION_THRESHOLD), less = names(v => v < -CONTRIBUTION_THRESHOLD);
  const lines = [];
  if (more) lines.push(`Used more in the comparison video: ${more}.`);
  if (less) lines.push(`Used less in the comparison video: ${less}.`);
  if (!more && !less) lines.push('No joint contributes clearly more or less in the comparison video.');
  const largest = jsvcrp.reduce((a, b) => (b.area > a.area ? b : a));
  if (jsvcrp.length > 1) lines.push(`Largest difference in synchronization: ${largest.joints.join(' and ')}.`);
  return lines;
}

function drawResults() {
  if (!results) return;
  drawContributions($('contributions'), results.joints, results.jcvpca);
  figures.forEach(figure => figure.draw());
}

function addFigure(section, caption, name, draw, description = caption) {
  const figure = document.createElement('figure'), canvas = document.createElement('canvas');
  canvas.className = 'plot';
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', description);
  figure.append(Object.assign(document.createElement('figcaption'), { textContent: caption }), canvas);
  $(section).append(figure);
  figures.push({ name, canvas, draw: () => draw(canvas) });
}

function showResults() {
  const { joints, jcvpca, jsvcrp } = results;
  $('summary').replaceChildren(...summarize(results).map(text =>
    Object.assign(document.createElement('li'), { textContent: text })));
  fillTable($('jcvpca'), ['', ...joints],
    jcvpca.map((row, i) => [`Component ${i + 1}`, ...row.map(v => (v > 0 ? '+' : '') + v.toFixed(2))]));
  figures = [];
  for (const id of ['phases', 'angle-angle', 'crp', 'pca', 'correlation']) $(id).replaceChildren();
  const { percent, details, angles } = results;
  const degrees = ({ mean, sd }) => `${Math.round(mean)}° ± ${Math.round(sd)}°`;
  jsvcrp.forEach((r, k) => {
    const pair = r.joints.join(' – '), file = r.joints.join('_');
    addFigure('phases', pair, `synchronization_${file}`,
      canvas => drawPhases(canvas, percent, r.reference, r.comparison, r.area), `${pair}, JsvCRP ${Math.round(r.area)}`);
    addFigure('angle-angle', pair, `angle-angle_${file}`,
      canvas => drawAngleAngle(canvas, r.joints, angles.reference, angles.comparison));
    const [first, second] = [details.reference.crp[k], details.comparison.crp[k]];
    addFigure('crp', `${pair}: ${degrees(first)} (reference), ${degrees(second)} (comparison)`, `crp_${file}`,
      canvas => drawCrp(canvas, percent, first.curve, second.curve));
  });
  for (const { id } of slots) {
    const { components, variance, correlation } = details[id], title = id[0].toUpperCase() + id.slice(1);
    const shown = components.slice(0, 3);
    addFigure('pca', `${title}: ${shown.map((_, i) => `component ${i + 1} ${Math.round(variance[i] * 100)}%`).join(', ')}`,
      `pca_${id}`, canvas => drawContributions(canvas, joints, shown));
    const box = document.createElement('div'), table = document.createElement('table');
    box.className = 'scroll';
    table.append(Object.assign(document.createElement('caption'), { textContent: title }));
    fillTable(table, ['', ...joints], correlation.map((row, i) => [joints[i], ...row.map(v => v.toFixed(2))]));
    box.append(table);
    $('correlation').append(box);
  }
  $('results').hidden = false;
  drawResults();
}

async function runComparison() {
  const joints = selected(), n = Number($('dof').value);
  setBusy(true);
  say($('message'), 'Comparing…');
  let failed = false;
  try {
    await new Promise(r => setTimeout(r, 50)); // show the message before the calculation starts
    const [reference, comparison] = slots.map(({ data: { result, range } }) => ({
      fs: result.fs,
      angles: Object.fromEntries(joints.map(j => [j, result.angles[j].slice(range[0], range[1] + 1)])),
    }));
    const output = await compare(reference, comparison, joints, n);
    setBusy(false);
    results = { joints, ...output, angles: { reference: reference.angles, comparison: comparison.angles } };
    showResults();
  } catch (error) {
    console.error(error);
    failed = true;
  }
  if (failed) {
    setBusy(false);
    say($('message'), 'The comparison failed. Try other joints or videos.', true);
  }
}

async function saveResults() {
  const button = $('save');
  button.disabled = true;
  say($('save-message'), '');
  try {
    const images = { 'joint_contribution.png': $('contributions') };
    for (const s of slots) images[`${s.id}_angles.png`] = s.plot;
    for (const { name, canvas } of figures) images[`${name.replaceAll(' ', '-').toLowerCase()}.png`] = canvas;
    const videos = Object.fromEntries(slots.map(s => [s.id, s.data]));
    download(await buildZip(videos, results, images), 'coordimotion_results.zip');
  } catch (error) {
    console.error(error);
    say($('save-message'), 'The download could not be created. Check your internet connection and try again.', true);
  } finally {
    button.disabled = false;
  }
}

// ---- Events ----

for (const slot of slots) {
  showExamples(slot);
  slot.file.addEventListener('change', () => {
    const file = slot.file.files[0];
    slot.file.value = '';
    if (!file) return;
    slot.keep.hidden = true;
    processVideo(slot, file);
  });
  slot.record.addEventListener('click', () => startCamera(slot));
  slot.stop.addEventListener('click', () => slot.camera?.stop());
  slot.cancel.addEventListener('click', () => slot.camera?.close());
  slot.from.addEventListener('input', () => moveSelection(slot, 0));
  slot.to.addEventListener('input', () => moveSelection(slot, 1));
}
$('joints').addEventListener('change', () => {
  updateSettings();
  slots.filter(s => s.data).forEach(detectStart);
});
$('dof').addEventListener('change', updateSettings);
$('compare').addEventListener('click', runComparison);
$('save').addEventListener('click', saveResults);
$('more').addEventListener('toggle', drawResults); // canvases get their size when the section opens
addEventListener('resize', () => {
  slots.filter(s => s.data).forEach(showSelection);
  drawResults();
});
