const LIVEKIT_CLIENT = 'https://cdn.jsdelivr.net/npm/livekit-client@2.24.0/dist/livekit-client.esm.mjs';
const VOICE_FORMATS = [
  ['audio/webm;codecs=opus', 'webm'],
  ['audio/ogg;codecs=opus', 'ogg'],
  ['audio/mp4', 'mp4'],
];

async function transcribeVoiceClip(file, api, headers, signal) {
  const { Room, RoomEvent } = await import(LIVEKIT_CLIENT).catch(() => {
    throw new Error('Could not load LiveKit. Try again.');
  });
  const response = await fetch(`${api}/api/voice/session`, { method: 'POST', headers, signal });
  const session = await response.json();
  if (!response.ok) throw new Error(session.detail || 'Could not start voice input.');
  if (signal.aborted) throw signal.reason;

  const room = new Room();
  let onAbort;
  try {
    return await new Promise((resolve, reject) => {
      onAbort = () => reject(signal.reason);
      signal.addEventListener('abort', onAbort, { once: true });
      room.on(RoomEvent.Disconnected, () => reject(new Error('Voice connection closed. Try again.')));
      room.registerTextStreamHandler('kapruka.voice.result', (reader, participant) => {
        if (participant.identity !== 'transcriber') return;
        reader.readAll().then(text => {
          const result = JSON.parse(text);
          if (!result.text) throw new Error(result.error || 'No speech detected. Try again.');
          resolve(result.text);
        }).catch(reject);
      });
      room.connect(session.url, session.token, { autoSubscribe: false, maxRetries: 0 })
        .then(() => room.localParticipant.sendFile(file, {
          topic: 'kapruka.voice.clip',
          mimeType: file.type,
          destinationIdentities: ['transcriber'],
        }))
        .catch(() => reject(new Error('Could not send the recording through LiveKit. Try again.')));
    });
  } finally {
    signal.removeEventListener('abort', onAbort);
    await room.disconnect().catch(() => {});
  }
}

function createVoiceInput({ api, button, status, headers, onTranscript, onError }) {
  const format = VOICE_FORMATS.find(([type]) => window.MediaRecorder?.isTypeSupported(type));
  const supported = Boolean(format && window.isSecureContext && navigator.mediaDevices?.getUserMedia);
  let enabled = false;
  let blocked = false;
  let active = null;

  function render() {
    const phase = active?.phase;
    const recording = phase === 'recording';
    button.hidden = !enabled;
    button.disabled = blocked || phase === 'starting' || phase === 'transcribing';
    button.classList.toggle('recording', recording);
    button.setAttribute('aria-pressed', String(recording));
    button.title = recording ? 'Finish recording' : 'Record a voice command';
    status.textContent = {
      starting: 'Waiting for microphone access…',
      recording: 'Recording. Press the microphone button to finish.',
      transcribing: 'Transcribing…',
    }[phase] || '';
  }

  function cancel() {
    const capture = active;
    active = null;
    if (capture) {
      clearTimeout(capture.timer);
      capture.controller.abort();
      capture.stream?.getTracks().forEach(track => track.stop());
    }
    render();
  }

  function finish(capture) {
    clearTimeout(capture.timer);
    capture.phase = 'transcribing';
    render();
    if (capture.recorder.state !== 'inactive') capture.recorder.stop();
  }

  async function transcribe(capture) {
    if (active !== capture) return;
    clearTimeout(capture.timer);
    capture.stream.getTracks().forEach(track => track.stop());
    capture.phase = 'transcribing';
    render();
    capture.timer = setTimeout(() => {
      cancel();
      onError('Voice input timed out. Try again.');
    }, 45000);
    try {
      const [, extension] = format;
      const file = new File(capture.chunks, `command.${extension}`, { type: capture.recorder.mimeType });
      if (!file.size) throw new Error('No audio was recorded. Try again.');
      const text = await transcribeVoiceClip(file, api, headers(), capture.controller.signal);
      if (active === capture) onTranscript(text);
    } catch (error) {
      if (active === capture) onError(error.message);
    } finally {
      if (active === capture) cancel();
    }
  }

  async function start() {
    const capture = { phase: 'starting', controller: new AbortController(), chunks: [] };
    active = capture;
    render();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (active !== capture) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      capture.stream = stream;
      const recorder = new MediaRecorder(stream, { mimeType: format[0], audioBitsPerSecond: 64000 });
      capture.recorder = recorder;
      recorder.addEventListener('dataavailable', event => {
        if (event.data.size) capture.chunks.push(event.data);
      });
      recorder.addEventListener('stop', () => transcribe(capture), { once: true });
      recorder.addEventListener('error', () => {
        if (active !== capture) return;
        cancel();
        onError('Could not record your microphone. Try again.');
      }, { once: true });
      recorder.start();
      capture.timer = setTimeout(() => finish(capture), 30000);
      capture.phase = 'recording';
      render();
    } catch (error) {
      if (active !== capture) return;
      cancel();
      onError(error.name === 'NotAllowedError'
        ? 'Allow microphone access to use voice input.'
        : 'Could not start your microphone.');
    }
  }

  button.addEventListener('click', () => {
    if (!enabled || blocked) return;
    if (!active) start();
    else if (active.phase === 'recording') finish(active);
  });
  window.addEventListener('pagehide', cancel);

  return {
    setEnabled(value) {
      enabled = value && supported;
      if (enabled) render();
      else cancel();
    },
    setBlocked(value) {
      blocked = value;
      if (blocked) cancel();
      else render();
    },
    cancel,
  };
}
