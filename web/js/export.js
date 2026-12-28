// Builds the ZIP with everything needed to check or reproduce a comparison.
const LANDMARKS = ['NOSE', 'LEFT_EYE_INNER', 'LEFT_EYE', 'LEFT_EYE_OUTER', 'RIGHT_EYE_INNER', 'RIGHT_EYE',
  'RIGHT_EYE_OUTER', 'LEFT_EAR', 'RIGHT_EAR', 'MOUTH_LEFT', 'MOUTH_RIGHT', 'LEFT_SHOULDER', 'RIGHT_SHOULDER',
  'LEFT_ELBOW', 'RIGHT_ELBOW', 'LEFT_WRIST', 'RIGHT_WRIST', 'LEFT_PINKY', 'RIGHT_PINKY', 'LEFT_INDEX',
  'RIGHT_INDEX', 'LEFT_THUMB', 'RIGHT_THUMB', 'LEFT_HIP', 'RIGHT_HIP', 'LEFT_KNEE', 'RIGHT_KNEE', 'LEFT_ANKLE',
  'RIGHT_ANKLE', 'LEFT_HEEL', 'RIGHT_HEEL', 'LEFT_FOOT_INDEX', 'RIGHT_FOOT_INDEX'];

const csv = rows => rows.map(row => row.join(',')).join('\n') + '\n';

const anglesCsv = ({ result, range }) => csv([
  ['time', 'selected', ...Object.keys(result.angles)],
  ...result.time.map((t, i) => [t, i >= range[0] && i <= range[1] ? 1 : 0,
    ...Object.values(result.angles).map(a => a[i])]),
]);

const landmarksCsv = ({ pose }) => csv([
  ['frame_number', 'time', 'landmark', 'x', 'y', 'z', 'visibility', 'world_x', 'world_y', 'world_z'],
  ...pose.frames.flatMap((f, n) => (f.image ?? []).map((p, i) =>
    [n, f.time, LANDMARKS[i], p.x, p.y, p.z, p.visibility, f.world[i].x, f.world[i].y, f.world[i].z])),
]);

const pair = r => r.joints.join(' - ');

const resultsCsv = ({ joints, jcvpca, jsvcrp }) => csv([
  ['metric', 'component', 'joints', 'value'],
  ...jcvpca.flatMap((row, i) => row.map((v, k) => ['JcvPCA', i + 1, joints[k], v])),
  ...jsvcrp.map(r => ['JsvCRP', '', pair(r), r.area]),
]);

const phasesCsv = ({ percent, jsvcrp, details }) => csv([
  ['percent', ...jsvcrp.flatMap(r => [`${pair(r)} (reference)`, `${pair(r)} (comparison)`])],
  ...percent.map((p, i) => [p, ...jsvcrp.flatMap((_, k) =>
    [details.reference.crp[k].curve[i], details.comparison.crp[k].curve[i]])]),
]);

// Metrics of each video on its own.
const detailsCsv = ({ joints, jsvcrp, details }) => csv([
  ['video', 'metric', 'component', 'joints', 'value'],
  ...Object.entries(details).flatMap(([video, d]) => [
    ...d.variance.map((v, i) => [video, 'PCA explained variance ratio', i + 1, '', v]),
    ...d.components.flatMap((row, i) => row.map((v, k) => [video, 'PCA loading', i + 1, joints[k], v])),
    ...jsvcrp.flatMap((r, k) => [
      [video, 'CRP circular mean (deg)', '', pair(r), d.crp[k].mean],
      [video, 'CRP circular standard deviation (deg)', '', pair(r), d.crp[k].sd],
      [video, 'Pearson correlation', '', pair(r), d.correlation[joints.indexOf(r.joints[0])][joints.indexOf(r.joints[1])]],
    ]),
  ]),
]);

const image = canvas => new Promise((resolve, reject) => canvas.toBlob(
  async blob => (blob ? resolve(new Uint8Array(await blob.arrayBuffer())) : reject(new Error('image'))), 'image/png'));

// videos: { reference, comparison }; figures: { 'name.png': canvas }
export async function buildZip(videos, results, figures) {
  const { zipSync, strToU8 } = await import('fflate');
  const files = {};
  const settings = {
    created: new Date().toISOString(),
    joints: results.joints,
    task_degrees_of_freedom: results.jcvpca.length,
    angles: 'MediaPipe world landmarks, 5th-order zero-phase low-pass filter at 3 Hz',
    velocities: '5th-order zero-phase low-pass filter at 10 Hz',
    jsvcrp: 'area under the shortest angle (0-180 degrees) between relative phases, degrees x % of movement',
    libraries: JSON.parse(document.querySelector('script[type=importmap]').textContent).imports,
  };
  for (const [id, data] of Object.entries(videos)) {
    const { result, range, pose } = data;
    settings[id] = {
      video: data.name,
      size: [pose.width, pose.height],
      frames_per_second: result.fs,
      frames: pose.frames.length,
      frames_without_person: result.missing,
      selected_seconds: range.map(i => result.time[i]),
      pose_detection: data.delegate,
    };
    files[`${id}_angles.csv`] = strToU8(anglesCsv(data));
    files[`${id}_landmarks.csv`] = strToU8(landmarksCsv(data));
  }
  files['results.csv'] = strToU8(resultsCsv(results));
  files['more_metrics.csv'] = strToU8(detailsCsv(results));
  files['relative_phases.csv'] = strToU8(phasesCsv(results));
  files['settings.json'] = strToU8(JSON.stringify(settings, null, 2));
  for (const [name, canvas] of Object.entries(figures)) files[`figures/${name}`] = await image(canvas);
  return new Blob([zipSync(files)], { type: 'application/zip' });
}

export function download(blob, filename) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
