import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AudioBufferLruCache,
  DEFAULT_MAX_BYTES,
  DEFAULT_MAX_CLIPS,
  WebAudioPlayer,
  audioCacheKey,
  deinterleaveFloat32Pcm,
  hasAudioQueryFlag,
  isBrowserAudioEnabled,
  readOutputClock,
  type AudioSourceMeta,
  type CachedAudioBuffer,
} from '../src/audio/player.js';

class MockAudioBuffer {
  readonly numberOfChannels: number;
  readonly length: number;
  readonly sampleRate: number;
  readonly duration: number;
  private readonly channels: Float32Array[];

  constructor(channels: number, length: number, sampleRate: number) {
    this.numberOfChannels = channels;
    this.length = length;
    this.sampleRate = sampleRate;
    this.duration = length / sampleRate;
    this.channels = Array.from({ length: channels }, () => new Float32Array(length));
  }

  getChannelData(channel: number): Float32Array {
    return this.channels[channel];
  }
}

class MockBufferSourceNode {
  buffer: AudioBuffer | null = null;
  onended: (() => void) | null = null;
  connected = false;
  stopped = false;
  disconnected = false;
  startedAt: { when: number; offset: number } | null = null;

  connect(): void {
    this.connected = true;
  }

  start(when = 0, offset = 0): void {
    this.startedAt = { when, offset };
  }

  stop(): void {
    this.stopped = true;
  }

  disconnect(): void {
    this.disconnected = true;
  }
}

class MockAudioContext {
  state: AudioContextState = 'running';
  currentTime = 0;
  outputLatency = 0;
  baseLatency = 0;
  outputContextTime: number | null = null;
  useOutputTimestamp = true;
  readonly destination = {} as AudioDestinationNode;
  readonly createdBuffers: MockAudioBuffer[] = [];
  readonly createdNodes: MockBufferSourceNode[] = [];
  resumeCalls = 0;
  closeCalls = 0;

  createBuffer(channels: number, length: number, sampleRate: number): AudioBuffer {
    const buf = new MockAudioBuffer(channels, length, sampleRate);
    this.createdBuffers.push(buf);
    return buf as unknown as AudioBuffer;
  }

  createBufferSource(): AudioBufferSourceNode {
    const node = new MockBufferSourceNode();
    this.createdNodes.push(node);
    return node as unknown as AudioBufferSourceNode;
  }

  getOutputTimestamp(): AudioTimestamp {
    if (!this.useOutputTimestamp) {
      return { contextTime: 0, performanceTime: 0 };
    }
    return { contextTime: this.outputContextTime ?? 0, performanceTime: 0 };
  }

  async resume(): Promise<void> {
    this.resumeCalls++;
    this.state = 'running';
  }

  async close(): Promise<void> {
    this.closeCalls++;
    this.state = 'closed';
  }
}

function makeResponse(
  pcm: Float32Array,
  sampleRate: number,
  channels: number,
  frames: number,
  status = 200,
): Response {
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength).slice();
  return new Response(bytes, {
    status,
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-Caliper-Sample-Rate': String(sampleRate),
      'X-Caliper-Channels': String(channels),
      'X-Caliper-Frames': String(frames),
    },
  });
}

function makeFakeCachedEntry(key: string, bytes: number): CachedAudioBuffer {
  const frames = Math.max(1, Math.floor(bytes / 4));
  return {
    key,
    buffer: new MockAudioBuffer(1, frames, 16000) as unknown as AudioBuffer,
    bytes,
    sampleRate: 16000,
    channels: 1,
    frames,
    sanitizedSamples: 0,
  };
}

test('isBrowserAudioEnabled enforces the dual off-by-default browser gate', async () => {
  assert.equal(hasAudioQueryFlag('?audio=1'), true);
  assert.equal(hasAudioQueryFlag('?token=abc&audio=1'), true);
  assert.equal(hasAudioQueryFlag('http://127.0.0.1:7399/v0/blueprint?token=abc&audio=1#section'), true);
  assert.equal(hasAudioQueryFlag(new URL('http://127.0.0.1:7399/v0/blueprint?audio=1')), true);
  assert.equal(hasAudioQueryFlag(new URLSearchParams('instrument=speech&audio=1')), true);
  assert.equal(hasAudioQueryFlag('?audio=0'), false);
  assert.equal(hasAudioQueryFlag('?audio=true'), false);
  assert.equal(hasAudioQueryFlag('?token=abc'), false);
  assert.equal(hasAudioQueryFlag(''), false);

  assert.equal(isBrowserAudioEnabled('?audio=1', true), true);
  assert.equal(isBrowserAudioEnabled('?token=t&audio=1', true), true);
  assert.equal(isBrowserAudioEnabled('?audio=1', false), false);
  assert.equal(isBrowserAudioEnabled('?audio=1', undefined), false);
  assert.equal(isBrowserAudioEnabled('?token=t', true), false);
  assert.equal(isBrowserAudioEnabled('', false), false);

  let contextsCreated = 0;
  let fetchesIssued = 0;
  const clip: AudioSourceMeta = {
    source: 'speech_audio',
    slot: 'speech_audio',
    sample_rate: 16000,
    channels: 1,
    frames: 1600,
    step: 1,
    generation: 1,
  };

  for (const [search, sessionAudio] of [
    ['?token=t', true],
    ['?audio=1', false],
    ['?audio=0', true],
    ['', false],
  ] as const) {
    const player = new WebAudioPlayer({
      base: 'http://127.0.0.1:7399',
      token: 'tok',
      search,
      sessionAudio,
      fetchImpl: async () => {
        fetchesIssued++;
        return new Response(new Uint8Array(0), { status: 200 });
      },
      createAudioContext: () => {
        contextsCreated++;
        return new MockAudioContext() as unknown as AudioContext;
      },
    });
    assert.equal(player.enabled, false);
    await player.syncSources({ speech_audio: clip });
    assert.equal(await player.play('speech_audio'), false);
    assert.equal(player.ingestPcm(clip, new Float32Array(1600)), false);
    player.seek(0.05);
    player.pause();
    assert.equal(player.playing(), false);
    assert.equal(player.position(), 0);
    assert.equal(player.duration('speech_audio'), 0);
    assert.equal(player.uiAudioInfo().enabled, false);
    assert.deepEqual(player.uiAudioInfo().clips, {});
    await player.dispose();
  }

  assert.equal(contextsCreated, 0);
  assert.equal(fetchesIssued, 0);
});

test('deinterleaveFloat32Pcm splits frames-first mono and stereo PCM and sanitizes non-finite values', () => {
  const monoBuf = new MockAudioBuffer(1, 5, 16000) as unknown as AudioBuffer;
  const monoPcm = new Float32Array([0.25, Number.NaN, -0.5, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]);
  assert.equal(deinterleaveFloat32Pcm(monoBuf, monoPcm, 5, 1), 3);
  assert.deepEqual(Array.from(monoBuf.getChannelData(0)), [0.25, 0, -0.5, 0, 0]);

  const stereoBuf = new MockAudioBuffer(2, 3, 48000) as unknown as AudioBuffer;
  const stereoPcm = new Float32Array([
    0.5, -0.5,
    Number.NaN, 0.25,
    -0.75, Number.POSITIVE_INFINITY,
  ]);
  assert.equal(deinterleaveFloat32Pcm(stereoBuf, stereoPcm, 3, 2), 2);
  assert.deepEqual(Array.from(stereoBuf.getChannelData(0)), [0.5, 0, -0.75]);
  assert.deepEqual(Array.from(stereoBuf.getChannelData(1)), [-0.5, 0.25, 0]);

  assert.throws(() => deinterleaveFloat32Pcm(stereoBuf, stereoPcm, 3, 3), RangeError);
  assert.throws(() => deinterleaveFloat32Pcm(stereoBuf, new Float32Array(4), 3, 2), RangeError);
});

test('AudioBufferLruCache enforces 16-entry and 64 MiB default eviction bounds', () => {
  const countCache = new AudioBufferLruCache();
  assert.equal(countCache.maxClips, DEFAULT_MAX_CLIPS);
  assert.equal(countCache.maxBytes, DEFAULT_MAX_BYTES);
  assert.equal(DEFAULT_MAX_CLIPS, 16);
  assert.equal(DEFAULT_MAX_BYTES, 64 * 1024 * 1024);

  for (let i = 0; i < 16; i++) {
    const key = audioCacheKey('speech', i, 1);
    assert.equal(countCache.set(key, makeFakeCachedEntry(key, 4096)), true);
  }
  // Touch entry 0 so entry 1 becomes least recently used; peek entry 1 without promoting it.
  assert.ok(countCache.get(audioCacheKey('speech', 0, 1)));
  assert.ok(countCache.peek(audioCacheKey('speech', 1, 1)));

  const key16 = audioCacheKey('speech', 16, 1);
  assert.equal(countCache.set(key16, makeFakeCachedEntry(key16, 4096)), true);
  assert.equal(countCache.stats().clips, 16);
  assert.equal(countCache.has(audioCacheKey('speech', 0, 1)), true);
  assert.equal(countCache.has(audioCacheKey('speech', 1, 1)), false);
  assert.equal(countCache.has(key16), true);

  // Byte budget eviction at the 64 MiB default ceiling (3 x 24 MiB = 72 MiB > 64 MiB -> evicts oldest).
  const byteCache = new AudioBufferLruCache();
  const chunk24M = 24 * 1024 * 1024;
  assert.equal(byteCache.set('a:1:1', makeFakeCachedEntry('a:1:1', chunk24M)), true);
  assert.equal(byteCache.set('a:2:1', makeFakeCachedEntry('a:2:1', chunk24M)), true);
  assert.equal(byteCache.stats().bytes, 48 * 1024 * 1024);
  assert.equal(byteCache.set('a:3:1', makeFakeCachedEntry('a:3:1', chunk24M)), true);
  assert.equal(byteCache.has('a:1:1'), false);
  assert.equal(byteCache.has('a:2:1'), true);
  assert.equal(byteCache.has('a:3:1'), true);
  assert.equal(byteCache.stats().bytes, 48 * 1024 * 1024);

  // An entry larger than maxBytes is rejected without disturbing existing entries.
  assert.equal(byteCache.set('too_big:1:1', makeFakeCachedEntry('too_big:1:1', DEFAULT_MAX_BYTES + 4)), false);
  assert.equal(byteCache.stats().clips, 2);
});

test('WebAudioPlayer handles play, pause, seek, natural EOF, stale onended guard, and step reset', async () => {
  const ctx = new MockAudioContext();
  ctx.state = 'suspended';
  ctx.currentTime = 1.0;
  ctx.outputContextTime = 1.0;
  let contextsCreated = 0;

  const player = new WebAudioPlayer({
    base: 'http://127.0.0.1:7399',
    token: 'viewer-token',
    search: '?audio=1',
    sessionAudio: true,
    createAudioContext: () => {
      contextsCreated++;
      return ctx as unknown as AudioContext;
    },
  });

  // Lazy AudioContext creation before any clip ingest or play.
  assert.equal(contextsCreated, 0);
  assert.equal(player.audioContextState, 'uninitialized');

  const meta1: AudioSourceMeta = {
    source: 'speech_audio',
    slot: 'speech_audio',
    sample_rate: 16000,
    channels: 1,
    frames: 32000, // 2.0 s
    step: 1,
    generation: 1,
  };
  assert.equal(player.ingestPcm(meta1, new Float32Array(32000)), true);
  assert.equal(contextsCreated, 1);
  assert.equal(player.duration('speech_audio'), 2.0);
  assert.equal(player.sampleRate('speech_audio'), 16000);
  assert.equal(player.channels('speech_audio'), 1);

  assert.equal(await player.play('speech_audio'), true);
  assert.equal(ctx.resumeCalls, 1);
  assert.equal(player.playing(), true);
  assert.equal(ctx.createdNodes.length, 1);
  const firstNode = ctx.createdNodes[0];
  assert.deepEqual(firstNode.startedAt, { when: 0, offset: 0 });

  // Advance hardware clock by 0.45 s.
  ctx.currentTime = 1.45;
  ctx.outputContextTime = 1.45;
  assert.ok(Math.abs(player.position() - 0.45) < 1e-6);

  // Seek while playing creates a fresh single-use AudioBufferSourceNode and stops the previous one.
  const staleCallback = firstNode.onended;
  assert.ok(staleCallback);
  player.seek(1.25);
  assert.equal(firstNode.stopped, true);
  assert.equal(firstNode.disconnected, true);
  assert.equal(firstNode.onended, null);
  assert.equal(ctx.createdNodes.length, 2);
  const secondNode = ctx.createdNodes[1];
  assert.deepEqual(secondNode.startedAt, { when: 0, offset: 1.25 });
  assert.ok(Math.abs(player.position() - 1.25) < 1e-6);

  // Even a queued stale onended callback from the replaced node is ignored by nodeGen.
  staleCallback();
  assert.equal(player.playing(), true);
  assert.ok(Math.abs(player.position() - 1.25) < 1e-6);

  // Pause freezes playhead at exact hardware position.
  ctx.currentTime = 1.55;
  ctx.outputContextTime = 1.55;
  player.pause();
  assert.equal(player.playing(), false);
  assert.ok(Math.abs(player.position() - 1.35) < 1e-6);
  ctx.currentTime = 2.5;
  ctx.outputContextTime = 2.5;
  assert.ok(Math.abs(player.position() - 1.35) < 1e-6);

  // Non-finite seek throws RangeError; out-of-range seek clamps to [0, duration].
  assert.throws(() => player.seek(Number.NaN), RangeError);
  assert.throws(() => player.seek(Number.POSITIVE_INFINITY), RangeError);
  player.seek(-5);
  assert.equal(player.position(), 0);
  player.seek(99);
  assert.equal(player.position(), 2.0);

  // Play from EOF wraps back to 0.0 and stops naturally on active node's onended.
  assert.equal(await player.play(), true);
  assert.equal(player.playing(), true);
  const eofNode = ctx.createdNodes.at(-1)!;
  assert.deepEqual(eofNode.startedAt, { when: 0, offset: 0 });
  eofNode.onended?.();
  assert.equal(player.playing(), false);
  assert.equal(player.position(), 2.0);

  // Step change pauses active playback and resets playhead to 0.0 without auto-playing.
  assert.equal(await player.play(), true);
  ctx.currentTime = 2.8;
  ctx.outputContextTime = 2.8;
  assert.ok(player.position() > 0);
  player.setStep(2);
  assert.equal(player.playing(), false);
  assert.equal(player.position(), 0);

  await player.dispose();
  assert.equal(ctx.closeCalls, 1);
  assert.equal(player.enabled, false);
});

test('readOutputClock and WebAudioPlayer clamp backward clock jitter within a play segment', async () => {
  const ctx = new MockAudioContext();
  ctx.useOutputTimestamp = false;
  ctx.currentTime = 2.0;
  ctx.outputLatency = 0.032;
  ctx.baseLatency = 0.005;
  assert.ok(Math.abs(readOutputClock(ctx as unknown as AudioContext) - 1.968) < 1e-6);

  // Falls back to baseLatency when outputLatency is 0.
  ctx.outputLatency = 0;
  assert.ok(Math.abs(readOutputClock(ctx as unknown as AudioContext) - 1.995) < 1e-6);

  // Prefers getOutputTimestamp().contextTime when positive.
  ctx.useOutputTimestamp = true;
  ctx.outputContextTime = 1.97;
  assert.ok(Math.abs(readOutputClock(ctx as unknown as AudioContext) - 1.97) < 1e-6);

  const player = new WebAudioPlayer({
    base: 'http://127.0.0.1:7399',
    search: '?audio=1',
    sessionAudio: true,
    createAudioContext: () => ctx as unknown as AudioContext,
  });
  player.ingestPcm(
    { source: 'clip', slot: 'clip', sample_rate: 16000, channels: 1, frames: 32000, step: 1, generation: 1 },
    new Float32Array(32000),
  );
  ctx.currentTime = 5.0;
  ctx.outputContextTime = 5.0;
  await player.play('clip');

  ctx.currentTime = 5.25;
  ctx.outputContextTime = 5.25;
  const p1 = player.position();
  assert.ok(Math.abs(p1 - 0.25) < 1e-6);

  // Simulate backward hardware timestamp jitter: playhead stays monotonic at high-water mark.
  ctx.outputContextTime = 5.20;
  assert.equal(player.position(), p1);

  // Advances again once clock moves past high-water mark.
  ctx.currentTime = 5.40;
  ctx.outputContextTime = 5.40;
  assert.ok(Math.abs(player.position() - 0.40) < 1e-6);

  // Explicit backward seek resets the high-water mark cleanly.
  player.seek(0.10);
  assert.ok(Math.abs(player.position() - 0.10) < 1e-6);

  // Batch applyActions caps at 16 actions per frame and updates uiAudioInfo().
  const actions = Array.from({ length: 20 }, (_, i) => ({
    kind: 'seek' as const,
    seconds: 0.05 * (i + 1),
  }));
  player.applyActions(actions);
  // Action #16 (index 15) sets 0.80 s; actions 17..20 are ignored by the 16-action frame cap.
  assert.ok(Math.abs(player.position() - 0.80) < 1e-6);
  const info = player.uiAudioInfo();
  assert.equal(info.enabled, true);
  assert.equal(info.playing, true);
  assert.equal(info.active_source, 'clip');
  assert.ok(Math.abs(info.position_s - 0.80) < 1e-6);
  assert.deepEqual(info.clips.clip, {
    sample_rate: 16000,
    channels: 1,
    frames: 32000,
    duration_s: 2.0,
  });

  await player.dispose();
});

test('WebAudioPlayer deduplicates Bearer-authenticated /v0/audio fetches and handles errors', async () => {
  const ctx = new MockAudioContext();
  const requests: { url: string; auth: string | null }[] = [];
  let releaseFirst!: () => void;
  const firstGate = new Promise<void>((resolve) => {
    releaseFirst = resolve;
  });

  const pcmStep1 = new Float32Array([0.25, -0.25, Number.NaN, 0.5]);
  const pcmStep2 = new Float32Array([0.1, 0.2, 0.3, 0.4]);

  const fetchImpl: typeof fetch = async (input, init) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const headers = new Headers(init?.headers);
    requests.push({ url, auth: headers.get('Authorization') });
    const parsed = new URL(url);
    const step = parsed.searchParams.get('step');
    if (step === '1') {
      await firstGate;
      return makeResponse(pcmStep1, 16000, 2, 2);
    }
    if (step === '2') {
      return makeResponse(pcmStep2, 16000, 1, 4);
    }
    return new Response('unauthorized', { status: 401 });
  };

  const errors: string[] = [];
  const player = new WebAudioPlayer({
    base: 'http://127.0.0.1:7399',
    token: () => 'secret-bearer-token',
    search: '?instrument=whisper&audio=1',
    sessionAudio: true,
    fetchImpl,
    createAudioContext: () => ctx as unknown as AudioContext,
    onError: (err) => errors.push(err.message),
  });

  const step1Meta: AudioSourceMeta = {
    source: 'speech_audio',
    slot: 'speech_audio',
    sample_rate: 16000,
    channels: 2,
    frames: 2,
    step: 1,
    generation: 1,
  };

  // Issue two concurrent syncSources calls for the same clip key: must deduplicate to 1 HTTP fetch.
  const pA = player.syncSources({ speech_audio: step1Meta });
  const pB = player.syncSources({ speech_audio: step1Meta });
  releaseFirst();
  await Promise.all([pA, pB]);

  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, 'http://127.0.0.1:7399/v0/audio?source=speech_audio&step=1');
  assert.equal(requests[0].auth, 'Bearer secret-bearer-token');

  const cached1 = player.getCachedBuffer(audioCacheKey('speech_audio', 1, 1));
  assert.ok(cached1);
  assert.deepEqual(Array.from(cached1.getChannelData(0)), [0.25, 0]);
  assert.deepEqual(Array.from(cached1.getChannelData(1)), [-0.25, 0.5]);

  // Step 1 -> Step 2 fetches step=2; stepping back to Step 1 hits the LRU cache with 0 extra fetches.
  const step2Meta: AudioSourceMeta = {
    source: 'speech_audio',
    slot: 'speech_audio',
    sample_rate: 16000,
    channels: 1,
    frames: 4,
    step: 2,
    generation: 2,
  };
  await player.syncSources({ speech_audio: step2Meta });
  assert.equal(requests.length, 2);
  assert.equal(requests[1].url, 'http://127.0.0.1:7399/v0/audio?source=speech_audio&step=2');

  await player.syncSources({ speech_audio: step1Meta });
  assert.equal(requests.length, 2);

  // HTTP 401 reports through onError without throwing an unhandled rejection.
  await player.syncSources({
    speech_audio: { ...step2Meta, step: 99, generation: 99 },
  });
  assert.equal(errors.length, 1);
  assert.match(errors[0], /401/);

  await player.dispose();
});
