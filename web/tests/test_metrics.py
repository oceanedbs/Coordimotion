"""Checks metrics.py against the desktop app's code on the same angles, then the JsvCRP corrections.

Run from anywhere: python web/tests/test_metrics.py
Needs the desktop app's dependencies (pandas, scipy, scikit-learn, seaborn, shapely).
"""
import contextlib
import io
import os
import sys
import tempfile
import types
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / 'web' / 'py'), str(ROOT)]
# scipy_func.py is missing from the repository; JcvPCA and JsvCRP do not use it.
sys.modules.setdefault('scipy_func', types.SimpleNamespace(argrelextrema=None, distance_correlation=None))

import angles
import coord_metrics2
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


def desktop(data, joints, folder, name):
    path = os.path.join(folder, name + '.csv')
    frame = pd.DataFrame({j: data[j] for j in joints})
    frame['time'] = np.arange(len(frame)) / 24
    frame.to_csv(path, index=False)
    return coord_metrics2.CoordinationMetric2(len(joints), [path], list_angles=list(joints), name=name, deg=True)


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
with tempfile.TemporaryDirectory() as folder:
    for a, b in ((1, 2), (1, 3), (2, 3)):
        for joints, n in ((JOINTS[:2], 2), (JOINTS[:3], 2), (JOINTS, 3)):
            with contextlib.redirect_stdout(io.StringIO()):
                first, second = (desktop(videos[v], joints, folder, f'video{v}') for v in (a, b))
                _, pca = first.plot_jcvpca(second, n)
                _, _, crp = first.plot_jsvcrp(second)
            plt.close('all')
            result = metrics.compare(*({'fs': 24, 'angles': videos[v]} for v in (a, b)), joints, n)
            area = desktop_areas(videos[a], videos[b], joints)
            expected = crp.iloc[0].to_numpy(dtype=float)
            pca_error = np.abs(np.array(result['jcvpca']) - pca).max()
            crp_error = np.abs(area - expected).max()
            print(f'videos {a}-{b}, {len(joints)} joints: JcvPCA error {pca_error:.1e}, '
                  f'JsvCRP error {crp_error:.2f} (values {expected.min():.0f} to {expected.max():.0f})')
            assert pca_error < 1e-6 and crp_error < 1

# Crossing curves add up, and only the shortest angle counts, whatever the number of turns.
percent = np.linspace(0, 100, 1001)
zero = np.zeros(1001)
assert np.isclose(metrics.jsvcrp(percent, zero, percent - 50), 2500)
assert np.isclose(metrics.jsvcrp(percent, zero, zero + 360), 0)
assert np.isclose(metrics.jsvcrp(percent, zero - 170, zero + 170), 2000)
assert np.isclose(metrics.jsvcrp(percent, zero, zero + 180), 18000)  # the largest possible value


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

# The plotted curves enclose exactly the reported area.
result = metrics.compare(*({'fs': 30, 'angles': videos[v]} for v in (1, 2)), JOINTS, 2)
for r in result['jsvcrp']:
    between = np.trapezoid(np.abs(np.subtract(r['comparison'], r['reference'])), result['percent'])
    assert abs(between - r['area']) < 5 and r['area'] <= 18000
print('ok')
