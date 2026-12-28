// Pose detection: decodes a video file frame by frame and returns MediaPipe landmarks.
const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';
const MAX_SIDE = 960; // pixels; the pose model itself works on 256x256 crops

let library;

async function createLandmarker(delegate) {
  library ??= (async () => {
    const vision = await import(`${MP}/vision_bundle.mjs`);
    return { vision, files: await vision.FilesetResolver.forVisionTasks(`${MP}/wasm`) };
  })().catch(error => { library = undefined; throw error; });
  const { vision, files } = await library;
  // One landmarker per video: VIDEO mode keeps tracking state between frames.
  return vision.PoseLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: 'VIDEO',
    numPoses: 1,
  });
}

// Calls onFrame(canvas, frame, progress) for each frame, with its real timestamp in seconds.
export async function extractPose(file, options = {}) {
  try {
    return await extract(file, options, 'no-preference');
  } catch (error) {
    if (error.name !== 'EncodingError') throw error;
    // Some hardware decoders accept a video and then fail on it: start again in software.
    return extract(file, options, 'prefer-software');
  }
}

async function extract(file, { delegate = 'CPU', onFrame }, hardwareAcceleration) {
  if (!('VideoDecoder' in window)) throw new Error('browser');
  const { Input, ALL_FORMATS, BlobSource, VideoSampleSink } = await import('mediabunny');
  const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  let landmarker;
  try {
    const track = await input.getPrimaryVideoTrack().catch(() => null);
    if (!track) throw new Error('unreadable');
    // Many browsers cannot read HEVC (H.265), the default on many phones: use a WebAssembly decoder.
    const software = hardwareAcceleration === 'prefer-software';
    if (await track.getCodec() === 'hevc' && (software || !(await track.canDecode()))) {
      const { registerHevcDecoder } = await import('@hevcjs/mediabunny-plugin');
      await registerHevcDecoder({ force: true });
    }
    if (!(await track.canDecode())) throw new Error('unreadable');
    const width = await track.getDisplayWidth(), height = await track.getDisplayHeight();
    const duration = await track.computeDuration();
    const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext('2d');
    const sink = new VideoSampleSink(track, { hardwareAcceleration });
    landmarker = await createLandmarker(delegate);
    const frames = [];
    let last = -1;
    for await (const sample of sink.samples()) {
      const { timestamp } = sample;
      sample.draw(ctx, 0, 0, canvas.width, canvas.height); // applies the video's rotation
      sample.close();
      const ms = Math.round(timestamp * 1000);
      if (ms <= last) continue; // MediaPipe needs increasing timestamps
      last = ms;
      const result = landmarker.detectForVideo(canvas, ms);
      const frame = {
        time: timestamp,
        image: result.landmarks[0] ?? null,
        world: result.worldLandmarks[0] ?? null,
      };
      frames.push(frame);
      onFrame?.(canvas, frame, Math.min(1, timestamp / duration));
      await new Promise(r => setTimeout(r)); // let the page repaint
    }
    return { frames, width, height };
  } finally {
    landmarker?.close();
    input.dispose();
  }
}
