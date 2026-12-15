// Browser WebAudio playback engine for Caliper Web (M33 Audio Playback).
//
// Off by default: activates only when the page URL carries ?audio=1 or &audio=1
// AND the host session advertises audio === true (or standalone WebSocket stream
// mode negotiated audio). Creates no AudioContext and issues no /v0/audio
// requests until enabled playback or clip readiness.
//
// Self-contained module with zero relative imports so it compiles cleanly under
// web/tsconfig.json and bundles directly with web/build.mjs.

export const AUDIO_MIN_SAMPLE_RATE = 8000;
export const AUDIO_MAX_SAMPLE_RATE = 192000;
export const AUDIO_MAX_CHANNELS = 2;
export const AUDIO_MAX_FRAMES = 16_760_832;
export const AUDIO_MAX_PAYLOAD_BYTES = 67_043_328;
export const DEFAULT_MAX_CLIPS = 16;
export const DEFAULT_MAX_BYTES = 64 * 1024 * 1024;
export const MAX_ACTIONS_PER_FRAME = 16;

/** Compact audio slot metadata delivered by panel.data in data["audio_sources"]. */
export interface AudioSourceMeta {
  source: string;
  slot?: string;
  sample_rate: number;
  channels: number;
  frames: number;
  duration_s?: number;
  step: number | null;
  generation: number | string;
}

export type AudioActionKind = 'play' | 'pause' | 'seek';

/** Playback command emitted by Luau UI pieces via Module["onUiAudio"]. */
export interface AudioAction {
  kind: AudioActionKind;
  source?: string;
  seconds?: number;
}

/** Per-clip metadata mirrored into Wasm UiFrameInput.audio.clips. */
export interface UiAudioClipMeta {
  sample_rate: number;
  channels: number;
  frames: number;
  duration_s: number;
}

/** Playback state mirrored into Wasm via caliper_views_feed_ui_audio(json). */
export interface UiAudioInfo {
  enabled: boolean;
  playing: boolean;
  position_s: number;
  active_source: string;
  clips: Record<string, UiAudioClipMeta>;
}

/** Diagnostic snapshot of the bounded AudioBuffer LRU cache. */
export interface AudioCacheStats {
  clips: number;
  bytes: number;
  maxClips: number;
  maxBytes: number;
  keys: string[];
}

export interface CachedAudioBuffer {
  readonly key: string;
  readonly buffer: AudioBuffer;
  readonly bytes: number;
  readonly sampleRate: number;
  readonly channels: number;
  readonly frames: number;
  readonly sanitizedSamples: number;
}

export interface WebAudioPlayerOptions {
  /** Base URL used to resolve /<apiPrefix>/audio requests. */
  base: URL | string;
  /** Bearer token string or getter returning the current session/viewer token. */
  token?: string | (() => string);
  /** HTTP API prefix without leading slash (defaults to 'v0'). */
  apiPrefix?: string;
  /** Host session audio flag from POST /v0/session (defaults to false). */
  sessionAudio?: boolean;
  /** Query string, URL, or URLSearchParams checked for audio=1 (defaults to location.search). */
  search?: string | URL | URLSearchParams;
  /** Maximum AudioBuffer entries kept in the LRU cache (default 16). */
  maxClips?: number;
  /** Maximum decoded PCM bytes kept in the LRU cache (default 64 MiB). */
  maxBytes?: number;
  /** Invoked when playback, playhead, or clip readiness changes. */
  onChange?: () => void;
  /** Invoked when fetching or decoding an audio clip fails. */
  onError?: (error: Error, source?: string) => void;
  /** Optional fetch override for custom transports or tests. */
  fetchImpl?: typeof fetch;
  /** Optional AudioContext factory override. */
  createAudioContext?: () => AudioContext;
}

interface NormalizedClipMeta {
  readonly slot: string;
  readonly source: string;
  readonly sampleRate: number;
  readonly channels: number;
  readonly frames: number;
  readonly durationSec: number;
  readonly step: number;
  readonly generation: number | string;
  readonly key: string;
}

function clamp(value: number, lo: number, hi: number): number {
  if (value <= lo) return lo;
  if (value >= hi) return hi;
  return value;
}

/** Returns true only when the URL search parameters carry audio=1 (?audio=1 or &audio=1). */
export function hasAudioQueryFlag(search?: string | URL | URLSearchParams): boolean {
  let params: URLSearchParams;
  if (search instanceof URLSearchParams) {
    params = search;
  } else if (search instanceof URL) {
    params = search.searchParams;
  } else if (typeof search === 'string') {
    const hash = search.indexOf('#');
    const clean = hash >= 0 ? search.slice(0, hash) : search;
    const q = clean.indexOf('?');
    params = new URLSearchParams(q >= 0 ? clean.slice(q + 1) : clean);
  } else if (typeof location !== 'undefined' && typeof location.search === 'string') {
    params = new URLSearchParams(location.search);
  } else {
    return false;
  }
  return params.get('audio') === '1';
}

/**
 * Dual off-by-default activation gate: requires BOTH URL flag audio=1
 * (?audio=1 or &audio=1) AND host session audio === true.
 */
export function isBrowserAudioEnabled(
  search: string | URL | URLSearchParams | undefined,
  sessionAudio: boolean | undefined,
): boolean {
  return sessionAudio === true && hasAudioQueryFlag(search);
}

/** Canonical cache key for a retained audio clip: `${source}:${step}:${generation}`. */
export function audioCacheKey(source: string, step: number, generation: number | string): string {
  return `${source}:${step}:${generation}`;
}

function isValidRate(rate: number): boolean {
  return Number.isInteger(rate) && rate >= AUDIO_MIN_SAMPLE_RATE && rate <= AUDIO_MAX_SAMPLE_RATE;
}

function isValidChannels(channels: number): boolean {
  return channels === 1 || channels === 2;
}

function isValidFrames(frames: number, channels: number): boolean {
  if (!Number.isInteger(frames) || frames < 1) return false;
  return frames * channels * 4 <= AUDIO_MAX_PAYLOAD_BYTES;
}

function parseHeaderInt(headers: Headers, name: string): number | null {
  const raw = headers.get(name);
  if (raw === null) return null;
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const n = Number(trimmed);
  return Number.isSafeInteger(n) ? n : null;
}

function normalizeClipMeta(slotKey: string, meta: AudioSourceMeta): NormalizedClipMeta | null {
  if (!meta || typeof meta !== 'object') return null;
  const source = typeof meta.source === 'string' && meta.source.length > 0 ? meta.source : slotKey;
  const slot = typeof meta.slot === 'string' && meta.slot.length > 0 ? meta.slot : slotKey;
  if (!source || !slot) return null;
  if (!isValidRate(meta.sample_rate) || !isValidChannels(meta.channels) || !isValidFrames(meta.frames, meta.channels)) {
    return null;
  }
  let step: number;
  if (meta.step === null || meta.step === undefined) {
    step = 0;
  } else if (typeof meta.step === 'number' && Number.isFinite(meta.step) && Math.trunc(meta.step) >= 0) {
    step = Math.trunc(meta.step);
  } else {
    return null;
  }
  const generation = typeof meta.generation === 'number' || typeof meta.generation === 'string'
    ? meta.generation
    : 0;
  const durationSec = meta.frames / meta.sample_rate;
  return {
    slot,
    source,
    sampleRate: meta.sample_rate,
    channels: meta.channels,
    frames: meta.frames,
    durationSec,
    step,
    generation,
    key: audioCacheKey(source, step, generation),
  };
}

/**
 * De-interleaves frames-first [frames, channels] little-endian float32 PCM into
 * AudioBuffer channel arrays and replaces any non-finite sample (NaN, +/-Inf) with 0.
 * Returns the count of sanitized non-finite samples.
 */
export function deinterleaveFloat32Pcm(
  buffer: AudioBuffer,
  interleaved: Float32Array,
  frames: number,
  channels: number,
): number {
  if (!isValidChannels(channels)) {
    throw new RangeError(`Unsupported audio channel count: ${channels}`);
  }
  if (!Number.isInteger(frames) || frames < 1 || buffer.length < frames || buffer.numberOfChannels < channels) {
    throw new RangeError(`AudioBuffer dimensions do not match [${frames}, ${channels}]`);
  }
  const required = frames * channels;
  if (interleaved.length < required) {
    throw new RangeError(`PCM length ${interleaved.length} is shorter than ${required} samples`);
  }

  let sanitized = 0;
  if (channels === 1) {
    const ch0 = buffer.getChannelData(0);
    for (let i = 0; i < frames; i++) {
      const s = interleaved[i];
      if (Number.isFinite(s)) {
        ch0[i] = s;
      } else {
        ch0[i] = 0;
        sanitized++;
      }
    }
    return sanitized;
  }

  const ch0 = buffer.getChannelData(0);
  const ch1 = buffer.getChannelData(1);
  for (let i = 0; i < frames; i++) {
    const base = i * 2;
    const left = interleaved[base];
    const right = interleaved[base + 1];
    if (Number.isFinite(left)) {
      ch0[i] = left;
    } else {
      ch0[i] = 0;
      sanitized++;
    }
    if (Number.isFinite(right)) {
      ch1[i] = right;
    } else {
      ch1[i] = 0;
      sanitized++;
    }
  }
  return sanitized;
}

/**
 * Reads the monotonic hardware output clock of an AudioContext in seconds.
 * Prefers getOutputTimestamp().contextTime when supported and positive,
 * otherwise falls back to currentTime minus outputLatency (or baseLatency).
 */
export function readOutputClock(ctx: AudioContext): number {
  if (typeof ctx.getOutputTimestamp === 'function') {
    const ts = ctx.getOutputTimestamp();
    if (ts && typeof ts.contextTime === 'number' && Number.isFinite(ts.contextTime) && ts.contextTime > 0) {
      return ts.contextTime;
    }
  }
  const outputLatency = typeof ctx.outputLatency === 'number' && Number.isFinite(ctx.outputLatency) && ctx.outputLatency > 0
    ? ctx.outputLatency
    : 0;
  const baseLatency = typeof ctx.baseLatency === 'number' && Number.isFinite(ctx.baseLatency) && ctx.baseLatency > 0
    ? ctx.baseLatency
    : 0;
  const latency = outputLatency > 0 ? outputLatency : baseLatency;
  return Math.max(0, ctx.currentTime - latency);
}

/** Bounded least-recently-used AudioBuffer cache capped by clip count and total PCM byte budget. */
export class AudioBufferLruCache {
  private readonly entries = new Map<string, CachedAudioBuffer>();
  private totalBytes = 0;
  readonly maxClips: number;
  readonly maxBytes: number;

  constructor(maxClips: number = DEFAULT_MAX_CLIPS, maxBytes: number = DEFAULT_MAX_BYTES) {
    this.maxClips = Math.max(1, Math.trunc(maxClips));
    this.maxBytes = Math.max(0, Math.trunc(maxBytes));
  }

  get(key: string): CachedAudioBuffer | undefined {
    const hit = this.entries.get(key);
    if (!hit) return undefined;
    this.entries.delete(key);
    this.entries.set(key, hit);
    return hit;
  }

  peek(key: string): CachedAudioBuffer | undefined {
    return this.entries.get(key);
  }

  has(key: string): boolean {
    return this.entries.has(key);
  }

  set(key: string, entry: CachedAudioBuffer): boolean {
    const existing = this.entries.get(key);
    if (existing) {
      this.entries.delete(key);
      this.totalBytes -= existing.bytes;
    }
    if (entry.bytes > this.maxBytes) {
      return false;
    }
    while ((this.entries.size >= this.maxClips || this.totalBytes + entry.bytes > this.maxBytes) && this.entries.size > 0) {
      const oldestKey = this.entries.keys().next().value;
      if (oldestKey === undefined) break;
      const oldest = this.entries.get(oldestKey);
      this.entries.delete(oldestKey);
      if (oldest) this.totalBytes -= oldest.bytes;
    }
    this.entries.set(key, entry);
    this.totalBytes += entry.bytes;
    return true;
  }

  delete(key: string): boolean {
    const existing = this.entries.get(key);
    if (!existing) return false;
    this.entries.delete(key);
    this.totalBytes -= existing.bytes;
    return true;
  }

  clear(): void {
    this.entries.clear();
    this.totalBytes = 0;
  }

  stats(): AudioCacheStats {
    return {
      clips: this.entries.size,
      bytes: this.totalBytes,
      maxClips: this.maxClips,
      maxBytes: this.maxBytes,
      keys: [...this.entries.keys()],
    };
  }
}

/**
 * Manages lazy WebAudio playback, binary /v0/audio fetching, bounded LRU caching,
 * single-use AudioBufferSourceNode lifecycle, and monotonic hardware clock sync.
 */
export class WebAudioPlayer {
  private readonly base: URL;
  private readonly getToken: () => string;
  private readonly apiPrefix: string;
  private readonly queryEnabled: boolean;
  private readonly fetchImpl: typeof fetch;
  private readonly createAudioContext: () => AudioContext;
  private readonly onChange?: () => void;
  private readonly onError?: (error: Error, source?: string) => void;
  private readonly cache: AudioBufferLruCache;

  private sessionAudio: boolean;
  private disposed = false;
  private ctx: AudioContext | null = null;

  private readonly boundClips = new Map<string, NormalizedClipMeta>();
  private readonly inFlight = new Map<string, Promise<CachedAudioBuffer>>();
  private readonly controllers = new Map<string, AbortController>();

  private activeSlot = '';
  private activeClipKey = '';
  private activeBuffer: AudioBuffer | null = null;
  private activeDuration = 0;
  private outerStep: number | null | undefined = undefined;

  private activeNode: AudioBufferSourceNode | null = null;
  private nodeGen = 0;
  private playIntentGen = 0;
  private isPlaying = false;
  private nodeStarted = false;
  private offsetSec = 0;
  private startCtxTime = 0;
  private playSegmentHighWater = 0;

  constructor(options: WebAudioPlayerOptions) {
    this.base = options.base instanceof URL ? options.base : new URL(options.base);
    const tokenOpt = options.token;
    this.getToken = typeof tokenOpt === 'function' ? tokenOpt : () => tokenOpt ?? '';
    this.apiPrefix = (options.apiPrefix ?? 'v0').replace(/^\/+|\/+$/g, '') || 'v0';
    this.sessionAudio = options.sessionAudio === true;
    this.queryEnabled = hasAudioQueryFlag(options.search);
    this.fetchImpl = options.fetchImpl ?? ((input, init) => globalThis.fetch(input, init));
    this.createAudioContext = options.createAudioContext ?? (() => new AudioContext());
    this.onChange = options.onChange;
    this.onError = options.onError;
    this.cache = new AudioBufferLruCache(options.maxClips ?? DEFAULT_MAX_CLIPS, options.maxBytes ?? DEFAULT_MAX_BYTES);
  }

  /** True only when both host session audio === true and page query carries audio=1. */
  get enabled(): boolean {
    return !this.disposed && this.sessionAudio && this.queryEnabled;
  }

  /** Lazily created AudioContext, or null when uninitialized or disabled. */
  get audioContext(): AudioContext | null {
    return this.ctx;
  }

  /** Current AudioContext state, or 'uninitialized' before lazy creation. */
  get audioContextState(): AudioContextState | 'uninitialized' {
    return this.ctx ? this.ctx.state : 'uninitialized';
  }

  /** Updates the host session audio gate (for example after POST /v0/session resolves). */
  setSessionAudio(enabled: boolean): void {
    const next = enabled === true;
    if (this.sessionAudio === next) return;
    const wasEnabled = this.enabled;
    this.sessionAudio = next;
    if (wasEnabled && !this.enabled) {
      this.abortInFlight();
      this.pauseAndResetToZero();
    }
  }

  /** Diagnostic cache statistics for tests and telemetry. */
  cacheStats(): AudioCacheStats {
    return this.cache.stats();
  }

  /** Returns the decoded AudioBuffer for a cached key, if present. */
  getCachedBuffer(key: string): AudioBuffer | null {
    return this.cache.peek(key)?.buffer ?? null;
  }

  /** Synchronizes bound audio clip metadata from panel.data's data["audio_sources"]. */
  async syncSources(audioSources: Record<string, AudioSourceMeta> | null | undefined): Promise<void> {
    if (!this.enabled) return;

    const next = new Map<string, NormalizedClipMeta>();
    if (audioSources && typeof audioSources === 'object') {
      for (const [slotKey, raw] of Object.entries(audioSources)) {
        const normalized = normalizeClipMeta(slotKey, raw);
        if (normalized) next.set(normalized.slot, normalized);
      }
    }

    let clipsChanged = next.size !== this.boundClips.size;
    if (!clipsChanged) {
      for (const [slot, meta] of next) {
        const prev = this.boundClips.get(slot);
        if (
          !prev ||
          prev.key !== meta.key ||
          prev.sampleRate !== meta.sampleRate ||
          prev.channels !== meta.channels ||
          prev.frames !== meta.frames
        ) {
          clipsChanged = true;
          break;
        }
      }
    }

    const prevActiveSlot = this.activeSlot;
    const prevActiveKey = this.activeClipKey;

    this.boundClips.clear();
    for (const [slot, meta] of next) {
      this.boundClips.set(slot, meta);
    }

    if (prevActiveSlot) {
      const updated = this.boundClips.get(prevActiveSlot);
      if (!updated) {
        this.pauseAndResetToZero();
        this.activeSlot = '';
        this.activeClipKey = '';
        this.activeBuffer = null;
        this.activeDuration = 0;
        this.selectDefaultSlotIfSole();
      } else if (updated.key !== prevActiveKey) {
        // Active (source, step, generation) changed: pause and reset playhead to 0.0 without auto-play.
        this.pauseAndResetToZero();
        this.activeClipKey = updated.key;
        this.activeDuration = updated.durationSec;
        this.outerStep = updated.step;
        const cached = this.cache.get(updated.key);
        this.activeBuffer = cached ? cached.buffer : null;
        if (cached) this.activeDuration = cached.buffer.duration;
      }
    } else {
      this.selectDefaultSlotIfSole();
    }

    if (clipsChanged || this.activeSlot !== prevActiveSlot || this.activeClipKey !== prevActiveKey) {
      this.onChange?.();
    }

    const fetches: Promise<unknown>[] = [];
    for (const meta of this.boundClips.values()) {
      if (this.cache.has(meta.key)) continue;
      if (this.activeClipKey === meta.key && this.activeBuffer !== null) continue;
      fetches.push(
        this.fetchAndCacheClip(meta).catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') return;
          const error = err instanceof Error ? err : new Error(String(err));
          this.onError?.(error, meta.source);
        }),
      );
    }

    if (fetches.length > 0) {
      await Promise.allSettled(fetches);
    }
  }

  /**
   * Notifies the player of an outer timeline step change.
   * Pauses active playback and resets the playhead to 0.0; never auto-plays.
   */
  setStep(step: number | null): void {
    if (!this.enabled) return;
    const normalized = typeof step === 'number' && Number.isFinite(step) ? Math.trunc(step) : null;
    const activeMeta = this.activeSlot ? this.boundClips.get(this.activeSlot) : undefined;
    const knownStep = this.outerStep !== undefined ? this.outerStep : activeMeta?.step;
    if (knownStep !== undefined && normalized !== knownStep) {
      this.pauseAndResetToZero();
    }
    this.outerStep = normalized;
  }

  /**
   * Directly ingests interleaved frames-first [frames, channels] float32 PCM
   * (used by the standalone WebSocket kind 9 stream path and direct tests).
   */
  ingestPcm(meta: AudioSourceMeta, interleaved: Float32Array): boolean {
    if (!this.enabled) return false;
    const slotKey = meta.slot || meta.source;
    const normalized = normalizeClipMeta(slotKey, meta);
    if (!normalized) return false;
    if (interleaved.length < normalized.frames * normalized.channels) return false;

    const ctx = this.ensureContext();
    const buffer = ctx.createBuffer(normalized.channels, normalized.frames, normalized.sampleRate);
    const sanitizedSamples = deinterleaveFloat32Pcm(buffer, interleaved, normalized.frames, normalized.channels);
    const entry: CachedAudioBuffer = {
      key: normalized.key,
      buffer,
      bytes: normalized.frames * normalized.channels * 4,
      sampleRate: normalized.sampleRate,
      channels: normalized.channels,
      frames: normalized.frames,
      sanitizedSamples,
    };
    this.cache.set(normalized.key, entry);
    this.boundClips.set(normalized.slot, normalized);

    if (this.activeSlot === normalized.slot) {
      if (this.activeClipKey !== normalized.key) {
        this.pauseAndResetToZero();
        this.activeClipKey = normalized.key;
      }
      this.activeBuffer = buffer;
      this.activeDuration = buffer.duration;
    } else if (!this.activeSlot && this.boundClips.size === 1) {
      this.activeSlot = normalized.slot;
      this.activeClipKey = normalized.key;
      this.activeBuffer = buffer;
      this.activeDuration = buffer.duration;
      this.offsetSec = 0;
      this.playSegmentHighWater = 0;
    }
    this.onChange?.();
    return true;
  }

  /**
   * Starts or resumes playback of the requested bound audio slot (or the active
   * or sole bound slot when omitted). Lazily creates and resumes AudioContext.
   */
  async play(source?: string): Promise<boolean> {
    if (!this.enabled) return false;

    const meta = this.resolveSlotMeta(source);
    if (!meta) return false;

    const switchingClip = this.activeSlot !== meta.slot || this.activeClipKey !== meta.key;
    if (switchingClip) {
      this.playIntentGen++;
      this.stopActiveNode();
      this.isPlaying = false;
      this.activeSlot = meta.slot;
      this.activeClipKey = meta.key;
      this.offsetSec = 0;
      this.playSegmentHighWater = 0;
      const cached = this.cache.get(meta.key);
      this.activeBuffer = cached ? cached.buffer : null;
      this.activeDuration = cached ? cached.buffer.duration : meta.durationSec;
    } else if (this.isPlaying) {
      return true;
    }

    if (this.activeDuration > 0 && this.offsetSec >= this.activeDuration) {
      this.offsetSec = 0;
      this.playSegmentHighWater = 0;
    }

    const ctx = this.ensureContext();
    // Kick off resume() synchronously within the user gesture stack when suspended.
    const resumePromise = ctx.state === 'suspended' ? ctx.resume() : null;

    this.isPlaying = true;
    const myPlayGen = ++this.playIntentGen;

    const cachedEntry = this.cache.get(meta.key);
    const readyBuffer = cachedEntry ? cachedEntry.buffer : this.activeBuffer;

    if (readyBuffer && !resumePromise && ctx.state === 'running') {
      this.activeBuffer = readyBuffer;
      this.activeDuration = readyBuffer.duration;
      this.startSourceNode(ctx, readyBuffer, this.offsetSec);
      this.onChange?.();
      return true;
    }

    try {
      const [entry] = await Promise.all([
        readyBuffer
          ? Promise.resolve(cachedEntry ?? {
              key: meta.key,
              buffer: readyBuffer,
              bytes: readyBuffer.numberOfChannels * readyBuffer.length * 4,
              sampleRate: readyBuffer.sampleRate,
              channels: readyBuffer.numberOfChannels,
              frames: readyBuffer.length,
              sanitizedSamples: 0,
            })
          : this.fetchAndCacheClip(meta),
        resumePromise ?? Promise.resolve(),
      ]);

      if (
        !this.enabled ||
        !this.isPlaying ||
        this.playIntentGen !== myPlayGen ||
        this.activeSlot !== meta.slot ||
        this.activeClipKey !== meta.key
      ) {
        return false;
      }

      this.activeBuffer = entry.buffer;
      this.activeDuration = entry.buffer.duration;
      this.startSourceNode(ctx, entry.buffer, this.offsetSec);
      this.onChange?.();
      return true;
    } catch (err: unknown) {
      if (this.playIntentGen === myPlayGen) {
        this.isPlaying = false;
        this.nodeStarted = false;
      }
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const error = err instanceof Error ? err : new Error(String(err));
        this.onError?.(error, meta.source);
      }
      this.onChange?.();
      return false;
    }
  }

  /** Pauses active playback and freezes the playhead at the exact current hardware position. */
  pause(): void {
    if (!this.enabled) return;
    if (!this.isPlaying) return;
    const frozen = this.position();
    this.playIntentGen++;
    this.stopActiveNode();
    this.isPlaying = false;
    this.offsetSec = frozen;
    this.playSegmentHighWater = frozen;
    this.onChange?.();
  }

  /**
   * Clamps finite seconds to [0, duration] and jumps immediately.
   * Restarts a fresh AudioBufferSourceNode at the new offset when currently playing.
   * Throws RangeError on non-finite input when enabled.
   */
  seek(seconds: number): void {
    if (!this.enabled) return;
    if (typeof seconds !== 'number' || !Number.isFinite(seconds)) {
      throw new RangeError('audio.seek requires a finite time in seconds');
    }
    const target = clamp(seconds, 0, this.activeDuration);
    this.offsetSec = target;
    this.playSegmentHighWater = target;

    if (this.isPlaying) {
      if (this.activeDuration > 0 && target >= this.activeDuration) {
        this.playIntentGen++;
        this.stopActiveNode();
        this.isPlaying = false;
        this.offsetSec = this.activeDuration;
        this.playSegmentHighWater = this.activeDuration;
      } else if (this.activeBuffer && this.ctx && this.ctx.state === 'running') {
        this.startSourceNode(this.ctx, this.activeBuffer, target);
      } else {
        // Pending async play() will observe the updated offsetSec when ready.
        this.stopActiveNode();
      }
    }
    this.onChange?.();
  }

  /**
   * Returns the monotonic playhead position in seconds within [0, duration].
   * Advances from the hardware output clock while playing, stays strictly
   * non-decreasing within an unbroken play segment, and freezes exactly on pause().
   */
  position(): number {
    if (!this.enabled || this.activeDuration <= 0) return 0;
    if (!this.isPlaying || !this.nodeStarted || !this.ctx) {
      return clamp(this.offsetSec, 0, this.activeDuration);
    }
    const clockNow = readOutputClock(this.ctx);
    const raw = clamp(this.offsetSec + (clockNow - this.startCtxTime), 0, this.activeDuration);
    if (raw > this.playSegmentHighWater) {
      this.playSegmentHighWater = raw;
    }
    return this.playSegmentHighWater;
  }

  /** True while audio playback is active. */
  playing(): boolean {
    return this.enabled && this.isPlaying;
  }

  /** Active bound audio slot name, or '' when disabled or unset. */
  activeSource(): string {
    return this.enabled ? this.activeSlot : '';
  }

  /** Duration in seconds (frames / sample_rate) for source or the active/sole slot, or 0. */
  duration(source?: string): number {
    if (!this.enabled) return 0;
    const meta = this.resolveSlotMeta(source);
    if (!meta) return 0;
    if (meta.key === this.activeClipKey && this.activeBuffer) {
      return this.activeBuffer.duration;
    }
    const cached = this.cache.peek(meta.key);
    return cached ? cached.buffer.duration : meta.durationSec;
  }

  /** Integer sample rate in Hz for source or the active/sole slot, or 0. */
  sampleRate(source?: string): number {
    if (!this.enabled) return 0;
    return this.resolveSlotMeta(source)?.sampleRate ?? 0;
  }

  /** Channel count (1 or 2) for source or the active/sole slot, or 0. */
  channels(source?: string): number {
    if (!this.enabled) return 0;
    return this.resolveSlotMeta(source)?.channels ?? 0;
  }

  /** Applies one Luau UI-piece audio action emitted via Module["onUiAudio"]. */
  applyAction(action: AudioAction): void {
    if (!this.enabled || !action || typeof action !== 'object') return;
    switch (action.kind) {
      case 'play':
        void this.play(action.source);
        return;
      case 'pause':
        this.pause();
        return;
      case 'seek':
        if (typeof action.seconds === 'number' && Number.isFinite(action.seconds)) {
          this.seek(action.seconds);
        }
        return;
    }
  }

  /** Applies a frame batch of Luau audio actions, capped at MAX_ACTIONS_PER_FRAME. */
  applyActions(actions: readonly AudioAction[]): void {
    if (!this.enabled || !Array.isArray(actions)) return;
    const limit = Math.min(actions.length, MAX_ACTIONS_PER_FRAME);
    for (let i = 0; i < limit; i++) {
      this.applyAction(actions[i]);
    }
  }

  /** Builds the UiAudioInfo snapshot fed back into Wasm via caliper_views_feed_ui_audio. */
  uiAudioInfo(): UiAudioInfo {
    const clips: Record<string, UiAudioClipMeta> = {};
    if (this.enabled) {
      for (const [slot, meta] of this.boundClips) {
        clips[slot] = {
          sample_rate: meta.sampleRate,
          channels: meta.channels,
          frames: meta.frames,
          duration_s: this.duration(slot),
        };
      }
    }
    return {
      enabled: this.enabled,
      playing: this.playing(),
      position_s: this.position(),
      active_source: this.activeSource(),
      clips,
    };
  }

  /** Stops playback, cancels in-flight fetches, clears the cache, and closes AudioContext. */
  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    this.playIntentGen++;
    this.stopActiveNode();
    this.isPlaying = false;
    this.offsetSec = 0;
    this.playSegmentHighWater = 0;
    this.abortInFlight();
    this.cache.clear();
    this.boundClips.clear();
    this.activeSlot = '';
    this.activeClipKey = '';
    this.activeBuffer = null;
    this.activeDuration = 0;
    const ctx = this.ctx;
    this.ctx = null;
    if (ctx && ctx.state !== 'closed') {
      try {
        await ctx.close();
      } catch {
        // Context already closed or shutting down.
      }
    }
  }

  private ensureContext(): AudioContext {
    if (!this.enabled) {
      throw new Error('WebAudioPlayer cannot create an AudioContext while disabled');
    }
    if (!this.ctx) {
      this.ctx = this.createAudioContext();
    }
    return this.ctx;
  }

  private selectDefaultSlotIfSole(): void {
    if (this.activeSlot || this.boundClips.size !== 1) return;
    const sole = this.boundClips.values().next().value;
    if (!sole) return;
    this.activeSlot = sole.slot;
    this.activeClipKey = sole.key;
    const cached = this.cache.peek(sole.key);
    this.activeBuffer = cached ? cached.buffer : null;
    this.activeDuration = cached ? cached.buffer.duration : sole.durationSec;
    this.offsetSec = 0;
    this.playSegmentHighWater = 0;
  }

  private resolveSlotMeta(source?: string): NormalizedClipMeta | null {
    if (source !== undefined && source.length > 0) {
      const direct = this.boundClips.get(source);
      if (direct) return direct;
      for (const meta of this.boundClips.values()) {
        if (meta.source === source) return meta;
      }
      return null;
    }
    if (this.activeSlot) {
      const active = this.boundClips.get(this.activeSlot);
      if (active) return active;
    }
    if (this.boundClips.size === 1) {
      return this.boundClips.values().next().value ?? null;
    }
    return null;
  }

  private pauseAndResetToZero(): void {
    const hadState = this.isPlaying || this.offsetSec !== 0 || this.playSegmentHighWater !== 0 || this.activeNode !== null;
    this.playIntentGen++;
    this.stopActiveNode();
    this.isPlaying = false;
    this.offsetSec = 0;
    this.playSegmentHighWater = 0;
    if (hadState) this.onChange?.();
  }

  private stopActiveNode(): void {
    this.nodeGen++;
    const node = this.activeNode;
    this.activeNode = null;
    this.nodeStarted = false;
    if (!node) return;
    node.onended = null;
    try {
      node.stop();
    } catch {
      // Node already stopped naturally.
    }
    try {
      node.disconnect();
    } catch {
      // Node already disconnected.
    }
  }

  private startSourceNode(ctx: AudioContext, buffer: AudioBuffer, offsetSec: number): void {
    this.stopActiveNode();
    const duration = buffer.duration;
    const startOffset = clamp(offsetSec, 0, duration);
    if (duration <= 0 || startOffset >= duration) {
      this.isPlaying = false;
      this.offsetSec = duration;
      this.playSegmentHighWater = duration;
      return;
    }

    const node = ctx.createBufferSource();
    node.buffer = buffer;
    node.connect(ctx.destination);

    const myNodeGen = this.nodeGen;
    node.onended = () => {
      if (this.nodeGen !== myNodeGen) return;
      this.activeNode = null;
      this.nodeStarted = false;
      this.isPlaying = false;
      this.offsetSec = this.activeDuration;
      this.playSegmentHighWater = this.activeDuration;
      this.onChange?.();
    };

    this.offsetSec = startOffset;
    this.playSegmentHighWater = startOffset;
    this.startCtxTime = ctx.currentTime;
    this.activeNode = node;
    this.nodeStarted = true;
    node.start(0, startOffset);
  }

  private abortInFlight(): void {
    for (const controller of this.controllers.values()) {
      controller.abort();
    }
    this.controllers.clear();
    this.inFlight.clear();
  }

  private fetchAndCacheClip(meta: NormalizedClipMeta): Promise<CachedAudioBuffer> {
    const cached = this.cache.get(meta.key);
    if (cached) return Promise.resolve(cached);

    const existing = this.inFlight.get(meta.key);
    if (existing) return existing;

    const controller = new AbortController();
    this.controllers.set(meta.key, controller);

    const promise = (async (): Promise<CachedAudioBuffer> => {
      const url = new URL(`/${this.apiPrefix}/audio`, this.base);
      url.searchParams.set('source', meta.source);
      url.searchParams.set('step', String(meta.step));

      const headers: Record<string, string> = { 'Accept': 'application/octet-stream' };
      const token = this.getToken();
      if (token) {
        headers['Authorization'] = `Bearer ${token}`;
      }

      const res = await this.fetchImpl(url.href, {
        method: 'GET',
        headers,
        cache: 'no-store',
        signal: controller.signal,
      });

      if (!res.ok) {
        throw new Error(`GET ${url.pathname} failed with HTTP ${res.status}`);
      }

      const headerRate = parseHeaderInt(res.headers, 'X-Caliper-Sample-Rate');
      const headerChannels = parseHeaderInt(res.headers, 'X-Caliper-Channels');
      const headerFrames = parseHeaderInt(res.headers, 'X-Caliper-Frames');

      const sampleRate = headerRate ?? meta.sampleRate;
      const channels = headerChannels ?? meta.channels;
      const frames = headerFrames ?? meta.frames;

      if (!isValidRate(sampleRate) || !isValidChannels(channels) || !isValidFrames(frames, channels)) {
        throw new Error(`Invalid audio metadata for ${meta.source}: rate=${sampleRate} channels=${channels} frames=${frames}`);
      }

      const raw = await res.arrayBuffer();
      const expectedBytes = frames * channels * 4;
      if (raw.byteLength !== expectedBytes) {
        throw new Error(`Audio PCM byte length mismatch for ${meta.source}: got ${raw.byteLength}, expected ${expectedBytes}`);
      }

      if (!this.enabled) {
        throw new DOMException('Audio playback disabled during fetch', 'AbortError');
      }

      const ctx = this.ensureContext();
      const buffer = ctx.createBuffer(channels, frames, sampleRate);
      const interleaved = new Float32Array(raw);
      const sanitizedSamples = deinterleaveFloat32Pcm(buffer, interleaved, frames, channels);

      const entry: CachedAudioBuffer = {
        key: meta.key,
        buffer,
        bytes: expectedBytes,
        sampleRate,
        channels,
        frames,
        sanitizedSamples,
      };
      this.cache.set(meta.key, entry);

      if (this.activeClipKey === meta.key) {
        this.activeBuffer = buffer;
        this.activeDuration = buffer.duration;
      }
      this.onChange?.();
      return entry;
    })();

    this.inFlight.set(meta.key, promise);
    const cleanup = (): void => {
      if (this.inFlight.get(meta.key) === promise) {
        this.inFlight.delete(meta.key);
      }
      if (this.controllers.get(meta.key) === controller) {
        this.controllers.delete(meta.key);
      }
    };
    void promise.then(cleanup, cleanup);
    return promise;
  }
}
