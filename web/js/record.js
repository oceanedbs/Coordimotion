// Camera recording. Nothing is sent anywhere: the recording is returned as a File.
const TYPES = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'];
const COUNTDOWN = 3; // seconds, to let someone alone step into view

export async function openCamera(preview) {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) throw new Error('no-camera');
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
  });
  preview.srcObject = stream;
  await preview.play();
  let recorder, timer, closed = false;
  return {
    // Resolves with the recording once stop() is called, or null if the camera was closed first.
    async record(onTick) {
      for (let left = COUNTDOWN; left > 0; left--) {
        onTick(`Starting in ${left}…`);
        await new Promise(r => setTimeout(r, 1000));
        if (closed) return null;
      }
      const type = TYPES.find(t => MediaRecorder.isTypeSupported(t));
      recorder = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 8e6 });
      const chunks = [], begin = performance.now();
      recorder.ondataavailable = e => chunks.push(e.data);
      const stopped = new Promise(r => { recorder.onstop = r; });
      recorder.start();
      const tick = () => onTick(`Recording: ${((performance.now() - begin) / 1000).toFixed(0)} s`);
      tick();
      timer = setInterval(tick, 500);
      await stopped;
      clearInterval(timer);
      if (closed) return null;
      const extension = recorder.mimeType.includes('mp4') ? 'mp4' : 'webm';
      const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
      return new File(chunks, `recording_${stamp}.${extension}`, { type: recorder.mimeType });
    },
    stop() { if (recorder?.state === 'recording') recorder.stop(); },
    close() {
      closed = true;
      this.stop();
      stream.getTracks().forEach(track => track.stop());
      preview.srcObject = null;
    },
  };
}
