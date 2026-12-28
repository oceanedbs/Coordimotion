"""Joint angles from MediaPipe pose landmarks. Runs in Pyodide and in normal Python."""
import json

import numpy as np

CUTOFF_HZ = 3.0  # same low-pass filter as the desktop app
ORDER = 5

# MediaPipe landmark indices (A, B, C); the angle is measured at B.
JOINTS = {
    'Left Wrist': (13, 15, 19),
    'Left Elbow': (11, 13, 15),
    'Left Shoulder': (23, 11, 13),
    'Left Hip': (25, 23, 11),
    'Left Knee': (27, 25, 23),
    'Left Ankle': (31, 27, 25),
    'Right Wrist': (14, 16, 20),
    'Right Elbow': (12, 14, 16),
    'Right Shoulder': (24, 12, 14),
    'Right Hip': (26, 24, 12),
    'Right Knee': (28, 26, 24),
    'Right Ankle': (32, 28, 26),
}


def joint_angle(points, joint):
    """Angle in degrees for `points` of shape (frames, 33, 3)."""
    a, b, c = (points[:, i] for i in JOINTS[joint])
    u, v = a - b, c - b
    cos = np.sum(u * v, axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def butter_low_pass(order, cutoff):
    """Same coefficients as scipy.signal.butter(order, cutoff); cutoff is relative to Nyquist."""
    k = np.arange(-order + 1, order, 2)
    poles = -np.exp(1j * np.pi * k / (2 * order)) * 4 * np.tan(np.pi * cutoff / 2)
    poles = (4 + poles) / (4 - poles)  # bilinear transform
    gain = np.prod(1 - poles).real / 2 ** order
    return gain * np.poly(-np.ones(order)), np.poly(poles).real


def filter_once(b, a, x):
    """Causal filter along axis 0, started in the steady state of the first sample."""
    n = len(a) - 1
    companion = np.eye(n, k=-1)
    companion[0] = -a[1:]
    z = np.outer(np.linalg.solve(np.eye(n) - companion.T, b[1:] - a[1:] * b[0]), x[0])
    y = np.empty_like(x)
    for i, sample in enumerate(x):
        y[i] = b[0] * sample + z[0]
        z = np.vstack([z[1:], np.zeros_like(z[:1])]) + np.outer(b[1:], sample) - np.outer(a[1:], y[i])
    return y


def low_pass(x, fs, cutoff=CUTOFF_HZ):
    """Zero-phase filter of x (frames, signals), equal to scipy.signal.filtfilt.

    Written with NumPy only: SciPy adds a 14 MB download and a slow start in the browser.
    """
    b, a = butter_low_pass(ORDER, cutoff / (fs / 2))
    pad = 3 * len(a)
    x = np.vstack([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2:-pad - 2:-1]])
    y = filter_once(b, a, filter_once(b, a, x)[::-1])[::-1]
    return y[pad:-pad]


def compute(times, points):
    """Filtered angles on a uniform time base.

    Phone videos can have a variable frame rate and frames without a detected
    person (NaN); both are handled by linear interpolation on the real timestamps.
    """
    times = np.asarray(times, dtype=float)
    points = np.asarray(points, dtype=float)
    valid = ~np.isnan(points).any(axis=(1, 2))
    if valid.sum() < 20:
        raise ValueError('too few frames with a detected person')
    t, p = times[valid], points[valid]
    fs = 1.0 / np.median(np.diff(times))
    grid = np.arange(t[0], t[-1] + 0.5 / fs, 1.0 / fs)
    raw = np.column_stack([np.interp(grid, t, joint_angle(p, j)) for j in JOINTS])
    return {'fs': fs, 'time': grid, 'angles': dict(zip(JOINTS, low_pass(raw, fs).T)), 'missing': int((~valid).sum())}


def compute_json(payload):
    data = json.loads(payload)
    empty = [[np.nan] * 3] * 33
    result = compute(data['times'], [f if f else empty for f in data['world']])
    result['time'] = result['time'].tolist()
    result['angles'] = {j: a.tolist() for j, a in result['angles'].items()}
    return json.dumps(result)
