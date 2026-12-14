import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { decode, decodeFrame, encode, encodeFrame, MessageError } from '../src/protocol/codec.js';
import {
  AUDIO_MAX_CHANNELS, AUDIO_MAX_FRAMES, AUDIO_MAX_RATE_HZ, AUDIO_MIN_RATE_HZ, CAP_AUDIO,
  DTYPE, KIND_AUDIO, KIND_IDS, kindName, MSG, PROTOCOL_MINOR_3_2, RESOURCE_MAX_BYTES,
  type SnapshotMsg, type ViewsMsg,
} from '../src/protocol/messages.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const fixtureDir = path.resolve(here, '..', '..', 'tests', 'fixtures', 'wire_v3', 'v3_2');

test('Audio protocol constants match Wire 3.2 contract', () => {
  assert.equal(CAP_AUDIO, 'audio');
  assert.equal(KIND_AUDIO, 9);
  assert.equal(KIND_IDS.audio, 9);
  assert.equal(kindName(9), 'audio');
  assert.equal(AUDIO_MIN_RATE_HZ, 8000);
  assert.equal(AUDIO_MAX_RATE_HZ, 192000);
  assert.equal(AUDIO_MAX_CHANNELS, 2);
  assert.equal(AUDIO_MAX_FRAMES, 16760832);
  assert.equal(AUDIO_MAX_FRAMES * 4, RESOURCE_MAX_BYTES);
});

test('Audio golden snapshot decodes zero-copy Float32Array and round-trips', () => {
  const buf = new Uint8Array(fs.readFileSync(path.join(fixtureDir, 'audio_snapshot.bin')));
  const want = JSON.parse(fs.readFileSync(path.join(fixtureDir, 'audio_snapshot.json'), 'utf8'));
  const frame = decodeFrame(buf);
  assert.equal(frame.minor, PROTOCOL_MINOR_3_2);
  assert.deepEqual(frame.meta, want.meta);

  const msg = decode(buf) as SnapshotMsg;
  assert.equal(msg.type, 'snapshot');
  assert.equal(msg.kind, KIND_AUDIO);
  assert.equal(msg.view, 'speech_audio');
  assert.equal(msg.sample_rate, 16000);
  assert.deepEqual(msg.shape, [4, 2]);
  assert.deepEqual(msg.stats, [-0.5, 0.5, 0.5]);
  assert.ok(msg.data instanceof Float32Array);
  assert.equal(msg.data.buffer, buf.buffer);
  assert.deepEqual(Array.from(msg.data), [0.5, -0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.5]);
  assert.ok(msg.stamp instanceof BigInt64Array);
  assert.deepEqual(Array.from(msg.stamp), [1200n, 1763200000123456789n]);

  const reencoded = encode(msg, PROTOCOL_MINOR_3_2);
  const back = decode(reencoded) as SnapshotMsg;
  assert.equal(back.sample_rate, 16000);
  assert.deepEqual(back.shape, [4, 2]);
  assert.deepEqual(Array.from(back.data), Array.from(msg.data));
});

test('Audio VIEWS and SNAPSHOT validation accepts valid entries and rejects malformed frames', () => {
  const validView = {
    id: 1,
    name: 'speech_audio',
    kind: KIND_AUDIO,
    sample_rate: 16000,
    sources: [{ name: 'samples', dtype: 'f32', dims: [{ name: 'frame', size: 1600 }, { name: 'channel', size: 2 }] }],
    default: {},
  };
  const decodedViews = decode(encode({ type: 'views', session: 'clp-1-aaaaaa', views: [validView] })) as ViewsMsg;
  assert.equal(decodedViews.views[0].sample_rate, 16000);
  assert.equal(decodedViews.views[0].kind, KIND_AUDIO);

  const badViews: Record<string, unknown>[] = [
    { ...validView, sample_rate: 7999 },
    { ...validView, sample_rate: 192001 },
    { ...validView, sample_rate: true },
    { ...validView, default: { source: 'samples' } },
    { ...validView, sources: [{ name: 'data', dtype: 'f32', dims: [{ name: 'frame', size: 4 }, { name: 'channel', size: 1 }] }] },
    { ...validView, sources: [{ name: 'samples', dtype: 'i16', dims: [{ name: 'frame', size: 4 }, { name: 'channel', size: 1 }] }] },
    { ...validView, sources: [{ name: 'samples', dtype: 'f32', dims: [{ name: 'frame', size: 0 }, { name: 'channel', size: 1 }] }] },
    { ...validView, sources: [{ name: 'samples', dtype: 'f32', dims: [{ name: 'frame', size: 4 }, { name: 'channel', size: 3 }] }] },
    { ...validView, sources: [{ name: 'samples', dtype: 'f32', dims: [{ name: 'frame', size: AUDIO_MAX_FRAMES / 2 + 1 }, { name: 'channel', size: 2 }] }] },
  ];
  for (const entry of badViews) {
    const frame = encodeFrame(MSG.views, { session: 'clp-1-aaaaaa', views: [entry] });
    assert.throws(() => decode(frame), MessageError);
  }

  const pcm = new Float32Array([0.5, -0.5, 0.25, -0.25]);
  const pcmBytes = new Uint8Array(pcm.buffer);
  const snapMeta = {
    sub: 1, view: 'speech_audio', seq: 1, stamp_ns: 100, kind: KIND_AUDIO,
    data_view: {}, sample_rate: 48000, stats: [-0.5, 0.5, 0.3952847],
  };
  const validSnap = decode(encodeFrame(MSG.snapshot, snapMeta, [
    { name: 'data', dtype: DTYPE.f32, shape: [2, 2], encoding: 0, bytes: pcmBytes },
  ])) as SnapshotMsg;
  assert.equal(validSnap.sample_rate, 48000);
  assert.deepEqual(validSnap.shape, [2, 2]);

  const badSnaps: [Record<string, unknown>, { name: string; dtype: number; shape: number[]; encoding: number; bytes: Uint8Array }][] = [
    [{ ...snapMeta, sample_rate: 7999 }, { name: 'data', dtype: DTYPE.f32, shape: [2, 2], encoding: 0, bytes: pcmBytes }],
    [{ ...snapMeta, sample_rate: 192001 }, { name: 'data', dtype: DTYPE.f32, shape: [2, 2], encoding: 0, bytes: pcmBytes }],
    [{ ...snapMeta, sample_rate: true }, { name: 'data', dtype: DTYPE.f32, shape: [2, 2], encoding: 0, bytes: pcmBytes }],
    [{ ...snapMeta, stats: [0.0, 1.0] }, { name: 'data', dtype: DTYPE.f32, shape: [2, 2], encoding: 0, bytes: pcmBytes }],
    [{ ...snapMeta, stats: [null, 1.0, 0.5] }, { name: 'data', dtype: DTYPE.f32, shape: [2, 2], encoding: 0, bytes: pcmBytes }],
    [snapMeta, { name: 'data', dtype: DTYPE.i32, shape: [2, 2], encoding: 0, bytes: pcmBytes }],
    [snapMeta, { name: 'data', dtype: DTYPE.f32, shape: [4], encoding: 0, bytes: pcmBytes }],
    [snapMeta, { name: 'data', dtype: DTYPE.f32, shape: [0, 1], encoding: 0, bytes: new Uint8Array(0) }],
    [snapMeta, { name: 'data', dtype: DTYPE.f32, shape: [2, 3], encoding: 0, bytes: new Uint8Array(24) }],
    [snapMeta, { name: 'data', dtype: DTYPE.f32, shape: [2, 2], encoding: 1, bytes: pcmBytes }],
  ];
  for (const [meta, sec] of badSnaps) {
    assert.throws(() => decode(encodeFrame(MSG.snapshot, meta, [sec])), MessageError);
  }
});
