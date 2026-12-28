"""Checks angles.py against SciPy and known angles. Run: python tests/test_angles.py (needs numpy and scipy)"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).parents[1] / 'web' / 'py'))
import angles

rng = np.random.default_rng(0)

for fs in (24, 29.97, 60, 120):
    for n in (20, 100, 1000):
        x = 90 + np.cumsum(rng.normal(size=(n, 3)), axis=0)
        expected = filtfilt(*butter(5, 3 / (fs / 2)), x, axis=0)
        assert np.allclose(angles.low_pass(x, fs), expected, atol=1e-5), (fs, n)

points = np.zeros((1, 33, 3))
points[0, 11], points[0, 15] = (1, 0, 0), (0, 2, 0)
assert np.isclose(angles.joint_angle(points, 'Left Elbow')[0], 90)

points = rng.normal(size=(60, 33, 3))
points[10] = np.nan
result = angles.compute(np.arange(60) / 30, points)
assert result['missing'] == 1 and len(result['time']) == 60
assert all(np.isfinite(a).all() for a in result['angles'].values())
print('ok')
