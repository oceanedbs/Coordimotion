// Runs the Python analysis code in the browser with Pyodide.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';

let ready;

export function loadPython() {
  ready ??= (async () => {
    const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
    const py = await loadPyodide({ indexURL: PYODIDE });
    await py.loadPackage('numpy');
    for (const file of ['angles.py', 'metrics.py']) {
      const response = await fetch(new URL(`../py/${file}`, import.meta.url));
      if (!response.ok) throw new Error(`${file} not found`);
      py.FS.writeFile(file, await response.text());
    }
    return { angles: py.pyimport('angles'), metrics: py.pyimport('metrics') };
  })().catch(error => { ready = undefined; throw error; });
  return ready;
}

export async function computeAngles(times, world) {
  const { angles } = await loadPython();
  return JSON.parse(angles.compute_json(JSON.stringify({ times, world })));
}

// reference and comparison: { joint: [angles in degrees] }; n: number of principal components.
export async function compare(reference, comparison, joints, n) {
  const { metrics } = await loadPython();
  return JSON.parse(metrics.compare_json(JSON.stringify({ reference, comparison, joints, n })));
}
