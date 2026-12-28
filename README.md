# CoordiMotion

CoordiMotion compares joint coordination between two videos of a movement. It runs entirely in the web browser: **the videos never leave your device.**

**Open the app: https://oceanedbs.github.io/Coordimotion/**

You can also clone this repository and [run it on your computer](#run-it-on-your-computer).

![CoordiMotion comparing two example videos](docs/screenshot.png)

## How to use it

1. **Add two videos**, a reference and a comparison. Load a file, record with the camera, or click one of the example videos to try the app. The whole body should be visible.
2. **Check the skeleton** drawn on each video, and adjust the start and end of the movement.
3. **Choose the joints** and the number of degrees of freedom of the task, then press **Compare**.
4. **Read the results**, and download them as a ZIP file if you want to keep them. Nothing is saved when you close the page.

The first use downloads about 40 MB (pose model and Python), so it takes longer.

## What it measures

| Metric | Question it answers |
|---|---|
| **JcvPCA** | Does each joint contribute more or less to the movement? |
| **JsvCRP** | Are the joints synchronized differently? |
| Angle-angle plots, continuous relative phase, PCA, correlation | How does each movement look on its own? (under *More metrics*) |

The ZIP file contains the results, joint angles, body landmarks, relative phases, figures, and the settings used.

### Method

1. [MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) detects 33 body landmarks in each frame.
2. Joint angles are computed from the 3D world landmarks and smoothed with a 3 Hz low-pass filter.
3. JcvPCA applies PCA to the reference, projects the comparison onto it, and measures how much the weight of each joint changes.
4. JsvCRP is the area between the continuous (unwrapped) relative phases of the two movements, in degrees × % of movement. It is 0 for the same synchronization and has no upper limit: a full turn made by only one of the curves counts.

### Limits

- This is a research prototype, not a medical device. Joint angles are estimated from a single camera and have not been validated against motion capture.
- Tested in Chrome on a computer. Other browsers and phones still need testing.

## Run it on your computer

You need [Git](https://git-scm.com) and [Python 3](https://www.python.org). There is nothing else to install or build. Clone the repository and start a local web server:

```bash
git clone https://github.com/oceanedbs/Coordimotion.git
cd Coordimotion
python3 -m http.server 8000 --directory web
```

Then open http://localhost:8000 in your browser. Press `Ctrl+C` in the terminal to stop the server.

- If port 8000 is already in use, choose another number, for example 8001, in both the command and the address.
- On Windows, use `python` instead of `python3` if the command is not found.
- Opening `web/index.html` directly does not work: the app needs the web server.
- An internet connection is still needed to download the libraries and the pose model. Your videos stay on your computer.

## Project structure

```
web/               the app, published as it is on GitHub Pages
  js/              interface, pose detection, recording, plots, export
  examples/        example videos (faces blurred) and their thumbnails
  py/              joint angles and coordination metrics (NumPy, run in the browser with Pyodide)
tests/             checks of the calculations
data/              landmarks from the original example videos, used by the tests
```

Results from the blurred videos differ from those of the originals, because pose detection partly relies on the face. Use them to try the app, not as reference data.

To run the tests:

```bash
pip install numpy scipy pandas
python tests/test_angles.py
python tests/test_metrics.py
```

Every change to `web/` on the `main` branch is published automatically by [this workflow](.github/workflows/pages.yml).

## Citation

If you use CoordiMotion in your research, please cite:

> Dubois O., Roby-Brami A., Parry R., Jarrassé N. (2025). JcvPCA and JsvCRP: A set of metrics to evaluate changes in joint coordination strategies. *PLOS One*, 20(8), e0325792. https://doi.org/10.1371/journal.pone.0325792

The metrics are also available for Python in the [Coordination Metrics Toolbox](https://github.com/oceanedbs/CoordinationMetricsToolbox).

## Built with

[MediaPipe](https://github.com/google-ai-edge/mediapipe), [Pyodide](https://pyodide.org), [NumPy](https://numpy.org), [Mediabunny](https://mediabunny.dev), [hevc.js](https://hevcjs.dev) and [fflate](https://github.com/101arrowz/fflate).

The former desktop app is no longer maintained. Its code is in the history of this repository, and its last version can be [downloaded here](https://cloud.isir.upmc.fr/s/WTwscS8LSRQmaKK).
