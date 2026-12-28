"""JcvPCA and JsvCRP between two recordings, and the coordination metrics of each recording.

NumPy version of the calculations of the former desktop app, checked against its results in
tests/test_metrics.py. JsvCRP differs on purpose:
- the relative phases are unwrapped with full turns of 360 degrees, and the comparison is shifted by
  the whole number of turns that gives the smallest area, because the starting turn is arbitrary;
- parts where the relative phases cross do not cancel out;
- the velocity filter uses the video's real frame rate instead of assuming 120 frames/s.
"""
import json
from itertools import combinations

import numpy as np

from angles import low_pass

STEP = 0.01  # resampling step, in frames
VELOCITY_CUTOFF_HZ = 10


def prepare(degrees, fs):
    """Resampled angles (rad) and filtered velocities (rad/frame) from (frames, joints) in degrees."""
    x = np.radians(np.asarray(degrees, dtype=float))
    frames = np.arange(len(x))
    grid = np.arange(0, len(x) - 1 + STEP, STEP)
    position = np.column_stack([np.interp(grid, frames, column) for column in x.T])
    velocity = np.diff(position, axis=0) / np.diff(grid)[:, None]
    return position[1:], low_pass(velocity, fs=fs / STEP, cutoff=VELOCITY_CUTOFF_HZ)


def principal_components(x, n):
    """The first n components (rows) and their explained variance ratios."""
    variances, vectors = np.linalg.eigh(np.cov(x, rowvar=False).reshape(x.shape[1], -1))
    order = np.argsort(variances)[::-1][:n]
    return vectors[:, order].T, variances[order] / variances.sum()


def jcvpca(reference, comparison, n):
    """Change in each joint's contribution to each principal component, shape (n, joints)."""
    components, _ = principal_components(reference, n)
    reprojected, _ = principal_components(comparison @ components.T, n)
    return np.abs(reprojected @ components) - np.abs(components)


def phase_angles(position, velocity):
    """Phase angle of each joint (-180 to 180 degrees), at 0.1 % steps of the movement."""
    percent = np.arange(0, 100.1, 0.1)
    samples = np.arange(len(position) + 1) * STEP
    time = samples[1:] / samples[-1] * 100  # the first sample has no velocity
    data = np.hstack([position, velocity])
    after = np.minimum(np.searchsorted(time, percent[1:]), len(time) - 1)
    exact = time[after] == percent[1:]
    signals = np.where(exact[:, None], data[after], (data[after - 1] + data[after]) / 2)
    joints = position.shape[1]
    moving = signals[:, :joints].std(axis=0, ddof=1) >= 0.0005
    low, high = signals.min(axis=0), signals.max(axis=0)
    signals = 2 * (signals - low) / np.where(high > low, high - low, 1) - 1
    signals = signals[2:]
    phase = np.degrees(np.arctan2(signals[:, joints:], signals[:, :joints]))
    return percent[3:], np.where(moving, phase, 0)


def wrap(degrees):
    """The same angles between -180 and 180 degrees."""
    return (degrees + 180) % 360 - 180


def relative_phases(position, velocity):
    percent, phase = phase_angles(position, velocity)
    pairs = combinations(range(phase.shape[1]), 2)
    return percent, {(i, j): wrap(phase[:, i] - phase[:, j]) for i, j in pairs}


def continuous(percent, reference, comparison):
    """Two relative phases without jumps, the comparison shifted by whole turns to be closest to the reference."""
    reference, comparison = (np.unwrap(phase, period=360) for phase in (reference, comparison))
    turns = np.floor(np.median(comparison - reference) / 360)  # the best shift is this one or the next
    shifted = [comparison - 360 * k for k in (turns, turns + 1)]
    return reference, min(shifted, key=lambda curve: area_between(percent, reference, curve))


def area_between(percent, first, second):
    return float(np.trapezoid(np.abs(second - first), percent))


def jsvcrp(percent, reference, comparison):
    """Area between two continuous relative phases (degrees x % of movement)."""
    return area_between(percent, *continuous(percent, reference, comparison))


def describe(position, phases):
    """Coordination metrics of a single recording."""
    components, variance = principal_components(position, position.shape[1])
    largest = np.abs(components).argmax(axis=1)
    components *= np.sign(components[np.arange(len(components)), largest])[:, None]  # the sign is arbitrary
    crp = []
    for phase in phases.values():
        # Phases are angles: -179 and 179 degrees average to 180, not 0.
        mean = np.exp(1j * np.radians(phase)).mean()
        crp.append({'curve': phase.round(2).tolist(), 'mean': float(np.degrees(np.angle(mean))),
                    'sd': float(np.degrees(np.sqrt(-2 * np.log(min(1, max(abs(mean), 1e-12))))))})
    with np.errstate(invalid='ignore', divide='ignore'):
        correlation = np.nan_to_num(np.corrcoef(position, rowvar=False))  # 0 for a joint that does not move
    return {'components': components.tolist(), 'variance': variance.tolist(),
            'correlation': correlation.tolist(), 'crp': crp}


def compare(reference, comparison, joints, n):
    """Compares two recordings: {'fs': frames/s, 'angles': {joint: degrees}}."""
    a, b = (prepare(np.column_stack([data['angles'][j] for j in joints]), data['fs'])
            for data in (reference, comparison))
    percent, crp_a = relative_phases(*a)
    _, crp_b = relative_phases(*b)
    pairs = []
    for i, j in crp_a:
        first, second = continuous(percent, crp_a[i, j], crp_b[i, j])
        pairs.append({'joints': [joints[i], joints[j]],
                      'area': area_between(percent, first, second),
                      'reference': first.round(2).tolist(),
                      'comparison': second.round(2).tolist()})
    return {
        'jcvpca': jcvpca(a[0], b[0], n).tolist(),
        'percent': percent.round(1).tolist(),
        'jsvcrp': pairs,
        'details': {'reference': describe(a[0], crp_a), 'comparison': describe(b[0], crp_b)},
    }


def compare_json(payload):
    return json.dumps(compare(**json.loads(payload)))
