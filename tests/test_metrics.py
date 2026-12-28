"""Checks metrics.py against the results of the former desktop app, then the JsvCRP corrections.

desktop_results.json was produced by the desktop app's own code from the landmarks in data/*.csv.
Run from anywhere: python tests/test_metrics.py (needs numpy and pandas).
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'web' / 'py'))

import angles
import metrics

JOINTS = ['Right Shoulder', 'Right Elbow', 'Right Wrist', 'Right Hip']


def recording(number):
    """Angles from an example video, computed as the desktop app does."""
    data = pd.read_csv(ROOT / 'data' / f'video{number}.csv')
    order = data['landmark'].unique()
    table = data.pivot(index='frame_number', columns='landmark', values=['x', 'y', 'z'])
    points = np.stack([table[c][order].to_numpy() for c in 'xyz'], axis=2)
    raw = np.column_stack([angles.joint_angle(points, j) for j in JOINTS])
    return dict(zip(JOINTS, angles.low_pass(raw, 24).T))


def desktop_areas(a, b, joints):
    """JsvCRP with the desktop app's unwrapping, net area and frame rate, from the same phase angles."""
    curves = []
    for data in (a, b):
        percent, phase = metrics.phase_angles(*metrics.prepare(np.column_stack([data[j] for j in joints]), fs=120))
        phase[0] = 0
        phase = np.unwrap(phase, period=180, axis=0)
        curves.append([np.unwrap(np.round(phase[:, i] - phase[:, j], 5))
                       for i, j in combinations(range(len(joints)), 2)])
    return np.array([abs(np.trapezoid(second - first, percent)) for first, second in zip(*curves)])


videos = {n: recording(n) for n in (1, 2, 3)}
for case in json.loads((ROOT / 'tests' / 'desktop_results.json').read_text()):
    a, b = (videos[v] for v in case['videos'])
    result = metrics.compare({'fs': 24, 'angles': a}, {'fs': 24, 'angles': b}, case['joints'], case['dof'])
    details = result['details'].values()
    pca_error = np.abs(np.subtract(result['jcvpca'], case['jcvpca'])).max()
    crp_error = np.abs(desktop_areas(a, b, case['joints']) - case['jsvcrp']).max()
    print(f"videos {case['videos']}, {len(case['joints'])} joints: "
          f'JcvPCA error {pca_error:.1e}, JsvCRP error {crp_error:.2f}')
    assert pca_error < 1e-6 and crp_error < 1
    assert np.allclose([d['variance'] for d in details], case['variance'], atol=1e-6)
    assert np.allclose(np.abs([d['components'] for d in details]), case['loadings'], atol=1e-5)
    assert np.allclose([d['correlation'] for d in details], case['correlation'], atol=1e-6)

# Crossing curves add up, and only the shortest angle counts, whatever the number of turns.
percent = np.linspace(0, 100, 1001)
zero = np.zeros(1001)
assert np.isclose(metrics.jsvcrp(percent, zero, percent - 50), 2500)
assert np.isclose(metrics.jsvcrp(percent, zero, zero + 360), 0)
assert np.isclose(metrics.jsvcrp(percent, zero - 170, zero + 170), 2000)
assert np.isclose(metrics.jsvcrp(percent, zero, zero + 180), 18000)  # the largest possible value


# Average phase of an oscillation around 180 degrees: 180, not 0.
around = metrics.wrap(180 + 10 * np.sin(np.linspace(0, 20 * np.pi, 1000)))
crp = metrics.describe(np.random.default_rng(0).normal(size=(50, 2)), {(0, 1): around})['crp'][0]
assert abs(abs(crp['mean']) - 180) < 0.1 and 6 < crp['sd'] < 8


def movement(fs, lag):
    """A smooth 3 s movement of two joints, the second one delayed by `lag` seconds."""
    t = np.arange(0, 3, 1 / fs)
    wave = lambda s: 60 + 40 * np.sin(2 * np.pi * s / 3) + 10 * np.sin(4 * np.pi * s / 3)
    return {'fs': fs, 'angles': {'A': wave(t), 'B': wave(t - lag)}}


def area(first, second):
    return metrics.compare(first, second, ['A', 'B'], 2)['jsvcrp'][0]['area']


# The result must not depend on the frame rate, and must grow with the change in timing.
small, large = (area(movement(30, 0.1), movement(30, lag)) for lag in (0.2, 0.4))
print(f'same movement at 30 and 120 frames/s: {area(movement(30, 0.1), movement(120, 0.1)):.0f}; '
      f'delay +0.1 s: {small:.0f}; delay +0.3 s: {large:.0f}')
assert area(movement(30, 0.1), movement(120, 0.1)) < 0.1 * small
assert small < large

# The plotted curves have no jumps, and the plotted difference has exactly the reported area.
result = metrics.compare(*({'fs': 30, 'angles': videos[v]} for v in (1, 2)), JOINTS, 2)
for r in result['jsvcrp']:
    assert all(np.abs(np.diff(r[curve])).max() <= 180.02 for curve in ('reference', 'comparison'))
    gap = np.subtract(r['comparison'], r['reference'])
    assert np.allclose(np.abs(metrics.wrap(gap)), r['difference'], atol=0.05)  # same angles, whole turns apart
    assert abs(np.median(gap)) <= 180.02
    assert abs(np.trapezoid(r['difference'], result['percent']) - r['area']) < 5 and r['area'] <= 18000
print('ok')
