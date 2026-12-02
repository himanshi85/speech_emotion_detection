const LOW_HZ = 100;
const HIGH_HZ = 8000;
const BAND_COUNT = 36;

function bandRanges(analyser, sampleRate) {
  const binHz = sampleRate / analyser.fftSize;
  const ratio = HIGH_HZ / LOW_HZ;
  return Array.from({length: BAND_COUNT}, (_, i) => {
    const low = Math.ceil(LOW_HZ * ratio ** (i / BAND_COUNT) / binHz);
    const high = Math.ceil(LOW_HZ * ratio ** ((i + 1) / BAND_COUNT) / binHz);
    return [low, Math.min(analyser.frequencyBinCount, Math.max(low + 1, high))];
  });
}

export function connectSpectrum(context, source, canvas) {
  const graphics = canvas.getContext('2d');
  if (!graphics) return () => {};
  const analyser = context.createAnalyser();
  analyser.fftSize = 2048;
  analyser.smoothingTimeConstant = 0.75;
  source.connect(analyser);
  const samples = new Float32Array(analyser.frequencyBinCount);
  const ranges = bandRanges(analyser, context.sampleRate);
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let frame, lastDraw = -Infinity;

  function draw(now) {
    if (!canvas.isConnected) return;
    frame = requestAnimationFrame(draw);
    if (now - lastDraw < (reducedMotion.matches ? 250 : 32)) return;
    lastDraw = now;

    const scale = Math.min(devicePixelRatio || 1, 2);
    const width = Math.round(canvas.clientWidth * scale);
    const height = Math.round(canvas.clientHeight * scale);
    if (!width || !height) return;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    analyser.getFloatFrequencyData(samples);
    graphics.clearRect(0, 0, width, height);
    const gradient = graphics.createLinearGradient(0, height, 0, 0);
    gradient.addColorStop(0, '#3b6df1');
    gradient.addColorStop(1, '#76f2f4');
    graphics.fillStyle = gradient;
    const step = width / ranges.length;
    ranges.forEach(([low, high], i) => {
      let peak = -Infinity;
      for (let bin = low; bin < high; bin++) peak = Math.max(peak, samples[bin]);
      const fraction = Math.max(0, Math.min(1, (peak + 90) / 75));
      if (fraction) graphics.fillRect(i * step, height * (1 - fraction), step * .76, height * fraction);
    });
  }
  frame = requestAnimationFrame(draw);
  return () => {
    cancelAnimationFrame(frame);
    source.disconnect(analyser);
  };
}

export function bindPlaybackSpectrum(player, canvas, status) {
  let context, source, stop, disposed = false;
  async function play() {
    try {
      context ??= new AudioContext();
      await context.resume();
      if (disposed || player.paused || stop) return;
      if (!source) {
        source = context.createMediaElementSource(player);
        source.connect(context.destination);
      }
      stop = connectSpectrum(context, source, canvas);
      status.textContent = 'Playback signal';
    } catch {
      if (!disposed) status.textContent = 'Spectrum unavailable';
    }
  }
  function pause() {
    stop?.();
    stop = undefined;
    status.textContent = 'Playback paused';
  }
  player.addEventListener('play', play);
  player.addEventListener('pause', pause);
  return () => {
    disposed = true;
    player.removeEventListener('play', play);
    player.removeEventListener('pause', pause);
    player.pause();
    stop?.();
    source?.disconnect();
    context?.close().catch(() => {});
  };
}

export function acousticFrameAt(trace, sample, toleranceSamples) {
  let lo = 0, hi = trace.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (trace[mid].sample < sample) lo = mid + 1;
    else hi = mid;
  }
  const before = trace[lo - 1];
  const after = trace[lo];
  const closest = !after || (before && sample - before.sample <= after.sample - sample) ? before : after;
  return closest && Math.abs(closest.sample - sample) <= toleranceSamples && !closest.missing_audio ? closest : null;
}
