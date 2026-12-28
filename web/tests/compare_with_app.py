"""Compares landmarks exported by the web page with the CSV written by the desktop app.

Usage: python web/tests/compare_with_app.py data/video1.csv video1_landmarks.csv
Prints the mean absolute difference in degrees between raw (unfiltered) joint angles.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / 'py'))
import angles


def load(path, columns):
    data = pd.read_csv(path)
    order = data['landmark'].unique()  # MediaPipe order
    table = data.pivot(index='frame_number', columns='landmark', values=columns)
    return table.index, np.stack([table[c][order].to_numpy() for c in columns], axis=2)


app_frames, app = load(sys.argv[1], ['x', 'y', 'z'])
web_frames, web = load(sys.argv[2], ['x', 'y', 'z'])
_, world = load(sys.argv[2], ['world_x', 'world_y', 'world_z'])
common = app_frames.intersection(web_frames)
in_app, in_web = app_frames.isin(common), web_frames.isin(common)

print(f'{len(common)} common frames (app {len(app_frames)}, web {len(web_frames)})')
print(f"{'joint':16}{'detection':>10}{'formula':>10}{'total':>10}")
rows = []
for joint in angles.JOINTS:
    a = angles.joint_angle(app[in_app], joint)      # app landmarks, app formula
    b = angles.joint_angle(web[in_web], joint)      # web landmarks, app formula
    c = angles.joint_angle(world[in_web], joint)    # web landmarks, world coordinates
    rows.append([np.abs(b - a).mean(), np.abs(c - b).mean(), np.abs(c - a).mean()])
    print(f'{joint:16}' + ''.join(f'{v:10.1f}' for v in rows[-1]))
print(f"{'mean':16}" + ''.join(f'{v:10.1f}' for v in np.mean(rows, axis=0)))
