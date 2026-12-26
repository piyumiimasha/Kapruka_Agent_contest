const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const source = fs.readFileSync(path.join(__dirname, '../ui/voice.js'), 'utf8');

async function record(language = 'si') {
  const button = Object.assign(new EventTarget(), { classList: { toggle() {} }, setAttribute() {} });
  const select = Object.assign(new EventTarget(), { value: language, options: [] });
  const track = { stop() { this.stopped = true; } };
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  const transcripts = [];
  const errors = [];
  let recognition, recorder;
  class Recognition {
    start(input) { this.input = input; recognition = this; }
    stop() { this.stopped = true; }
    abort() { this.aborted = true; }
    result(text) {
      const result = Object.assign([{ transcript: text }], { isFinal: true });
      this.onresult({ resultIndex: 0, results: [result] });
    }
  }
  class MediaRecorder extends EventTarget {
    static isTypeSupported() { return true; }
    start() { recorder = this; }
  }
  const context = {
    window: { webkitSpeechRecognition: Recognition, MediaRecorder, isSecureContext: true, addEventListener() {} },
    navigator: { mediaDevices: { getUserMedia: async () => stream } },
    localStorage: { getItem() {} },
    MediaRecorder, AbortController, setTimeout, clearTimeout,
  };
  vm.runInNewContext(source, context);
  const voice = context.createVoiceInput({
    button, language: select, status: {},
    onTranscript: text => transcripts.push(text), onError: message => errors.push(message),
  });
  voice.setEnabled(true);
  const click = () => button.dispatchEvent(new Event('click'));
  click();
  await new Promise(resolve => setImmediate(resolve));
  return { voice, click, track, recognition, recorder, transcripts, errors };
}

test('Sinhala sends the microphone track to si-LK and inserts one final result', async () => {
  const { click, recognition, recorder, track, transcripts, errors } = await record();
  assert.equal(recorder, undefined);
  assert.equal(recognition.lang, 'si-LK');
  assert.equal(recognition.input, track);
  click();
  assert.ok(recognition.stopped);
  recognition.result('රෝස මල් පෙන්න');
  recognition.onend();
  assert.deepEqual(transcripts, ['රෝස මල් පෙන්න']);
  assert.deepEqual(errors, []);
  assert.ok(track.stopped);
});

test('cancelling ignores late recognition events and releases the microphone', async () => {
  const { voice, recognition, track, transcripts, errors } = await record();
  voice.cancel();
  recognition.result('රෝස මල් පෙන්න');
  recognition.onerror({ error: 'aborted' });
  assert.ok(recognition.aborted && track.stopped);
  assert.deepEqual(transcripts, []);
  assert.deepEqual(errors, []);
});

test('unexpected scripts and recognition errors leave the draft unchanged', async () => {
  for (const text of ['மலர்கள்', 'මට 꽃', '']) {
    const { recognition, transcripts, errors, track } = await record();
    if (text) recognition.result(text);
    else recognition.onerror({ error: 'network' });
    recognition.onend();
    assert.deepEqual(transcripts, []);
    assert.equal(errors.length, 1);
    assert.ok(track.stopped);
  }
});

test('English and Auto keep using the recorder', async () => {
  for (const language of ['en', 'auto']) {
    const { voice, recognition, recorder } = await record(language);
    voice.cancel();
    assert.ok(recorder);
    assert.equal(recognition, undefined);
  }
});
