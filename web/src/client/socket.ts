// The WebSocket implementation of StreamClient, and the registry that lets
// every element on a page with the same src share one socket.

import { hasAudioQueryFlag } from '../audio/player.js';
import { decode, encode, MessageError, WireError } from '../protocol/codec.js';
import {
  CAP, CAP_AUDIO, CAP_SCENES, CLOSE, KIND_AUDIO, LIMITS, LIMITS_31, type ControlMsg, type ControlReplyMsg, type ControlsMsg, type DataView, type Message, type SelectionMsg,
  type SessionIdentity, type SnapshotMsg, type ViewEntry, type ViewerEvent,
} from '../protocol/messages.js';
import {
  emit, type ConnectionState, type ControlAccess, type StreamClient, type StreamListener,
} from './stream.js';
import { isStreamUrl, ReplaySource, resolvePageUrl } from './replay.js';

const VERSION = '0.1.0';
type ControlRequest = Omit<ControlMsg, 'type' | 'request_id'>;
const INTERPRETATION_READS = new Set<string>([
  'feature.dictionary', 'feature.show', 'feature.examples', 'trace.status', 'trace.read',
]);

interface Sub {
  view: string;
  dataView?: DataView;
  /** SUBSCRIBE was sent on the current connection, for the view of this id. */
  sent: boolean;
  viewId: number;
  subscribeId: number;
}

/** Initial reconnect delay in milliseconds (matches the native producer's 0.5 s base). */
export const RECONNECT_BASE_MS = 500;
/** Maximum reconnect delay in milliseconds (matches the native producer's 30 s cap). */
export const RECONNECT_CAP_MS = 30_000;

/** Close codes after which reconnecting cannot help. */
const FINAL_CODES = new Set<number>([
  CLOSE.normal, CLOSE.goingAway, CLOSE.unsupportedMajor, CLOSE.roleRefused, CLOSE.protocolError,
]);

export interface SocketClientOptions {
  /** Explicitly opt in (true) or out (false) of wire capability "audio". */
  audio?: boolean;
}

export class SocketClient implements StreamClient {
  state: ConnectionState = 'connecting';
  session: SessionIdentity | null = null;
  views: readonly ViewEntry[] = [];
  /** 3.1: the server's capabilities, its control flag for this viewer, the session's controls and selections. */
  capabilities: readonly string[] = [];
  controls: ControlsMsg | null = null;
  readonly selections = new Map<string, SelectionMsg>();
  /** 3.2 draft: latest decoded KIND_AUDIO = 9 snapshots (zero-copy Float32Array views) when audio is active. */
  readonly audioSnapshots = new Map<string, SnapshotMsg>();
  private controlFlag = false;
  private replies = new Map<number, { op: ControlMsg['op']; name?: string; notify: (r: ControlReplyMsg) => void }>();
  private readonly setTimes = new Map<string, number>();
  private readonly setWaiting = new Map<string, { req: ControlRequest; onReply?: (r: ControlReplyMsg) => void; timer: ReturnType<typeof setTimeout> }>();

  private ws: WebSocket | null = null;
  private readonly listeners = new Set<StreamListener>();
  private readonly subs = new Map<number, Sub>();
  private nextSub = 1;
  private nextRequest = 1;
  private nextNonce = 1;
  /** Attached to a session: subscriptions may be sent. */
  private ready = false;
  private welcomed = false;
  private hub = false;
  private sessions: SessionIdentity[] = [];
  private attached: string | null = null;
  private attachSent: string | null = null;
  private closedByUs = false;
  private ended = false;
  private retries = 0;
  private _nextRetryDelayMs: number | null = null;
  private localFailure: string | null = null;
  private bytesQueued = 0;
  private helloEnd: number | null = null;
  private handshakeDeadline: number | null = null;
  private nextPingAt = 0;
  private ping: { nonce: number; end: number; deadline: number | null } | null = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly wantSession: string | null;
  private readonly wantAudio: boolean;

  constructor(readonly src: string, options?: SocketClientOptions) {
    let s: string | null = null;
    try {
      s = new URL(src).searchParams.get('session');
    } catch {
      /* a relative or malformed src fails in connect() */
    }
    this.wantSession = s;
    const pageHasAudio = typeof window !== 'undefined' && typeof window.location?.search === 'string'
      ? hasAudioQueryFlag(window.location.search)
      : false;
    this.wantAudio = options?.audio === true || (options?.audio !== false && pageHasAudio);
  }

  /** True when this socket negotiated wire audio (explicit audio: true or ?audio=1 on the page). */
  get audioEnabled(): boolean {
    return this.wantAudio;
  }

  get reconnecting(): boolean {
    return this.state === 'connecting' && !this.closedByUs && !this.ended && (this.retryTimer !== null || this.retries > 0);
  }

  get retryCount(): number {
    return this.retries;
  }

  get nextRetryDelayMs(): number | null {
    return this._nextRetryDelayMs;
  }

  connect(): void {
    if (this.ws || this.retryTimer || this.closedByUs || this.ended) return;
    this.open();
  }

  retryNow(): void {
    if (this.closedByUs || this.ended) return;
    if (this.retryTimer !== null) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
      this._nextRetryDelayMs = null;
      emit(this.listeners, 'onStatus', this.state);
      this.open();
      return;
    }
    if (!this.ws) {
      this._nextRetryDelayMs = null;
      emit(this.listeners, 'onStatus', this.state);
      this.open();
    }
  }

  close(): void {
    this.closedByUs = true;
    this.stopTimers();
    if (this.ws && this.ws.readyState <= WebSocket.OPEN) {
      try {
        if (this.ws.readyState === WebSocket.OPEN) this.send({ type: 'bye', reason: 'normal', message: '' });
        this.ws.close(CLOSE.normal);
      } catch {
        /* already closing */
      }
    }
    this.ws = null;
    this.setState('ended');
    this.failControlReplies();
  }

  listen(listener: StreamListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  subscribe(view: string, dataView?: DataView): number {
    const sub = this.nextSub++;
    this.subs.set(sub, { view, dataView, sent: false, viewId: -1, subscribeId: -1 });
    this.sendSub(sub);
    return sub;
  }

  unsubscribe(sub: number): void {
    const s = this.subs.get(sub);
    if (!s) return;
    this.subs.delete(sub);
    if (s.sent && this.ready) this.send({ type: 'unsubscribe', sub });
  }

  requestDataView(sub: number, dataView: DataView): number {
    const s = this.subs.get(sub);
    const id = this.nextRequest++;
    if (!s) return id;
    s.dataView = dataView;
    if (s.sent && this.ready) this.send({ type: 'view_request', request_id: id, sub, view: s.view, data_view: dataView });
    else this.sendSub(sub);
    return id;
  }

  sendEvent(event: ViewerEvent, sub?: number, seq?: number, dataView?: DataView): void {
    if (!this.ready) return;
    this.send({ type: 'event', view: event.view, event: event.type, detail: event.detail, sub, seq, data_view: dataView });
  }

  // --- 3.1: controls ----------------------------------------------------------

  controlAccess(): ControlAccess {
    const session = this.session;
    const sessionCaps = this.hub ? session?.capabilities ?? [] : this.capabilities;
    const shown = this.capabilities.includes(CAP.controls) && sessionCaps.includes(CAP.controls) && this.controls !== null;
    if (!shown) return { shown: false, allowed: false, reason: 'The script has no controls' };
    if (this.state === 'ended' || session?.state === 'ended') return { shown, allowed: false, reason: 'The session has ended' };
    if (!this.controlFlag) {
      return { shown, allowed: false, reason: this.hub ? 'The hub does not allow control (it runs without --allow-control)' : 'This viewer may not control the run' };
    }
    if (!this.ready) return { shown, allowed: false, reason: 'Not connected' };
    return { shown, allowed: true, reason: '' };
  }

  control(req: ControlRequest, onReply?: (reply: ControlReplyMsg) => void): number | null {
    if (!this.canControl(req)) return null;
    if (req.op !== 'set' || !req.name) return this.sendControl(req, onReply);
    // At most 30 sets a second for one parameter, ending with the last value.
    const name = req.name;
    const gap = 1000 / LIMITS_31.controlRateHz;
    const waiting = this.setWaiting.get(name);
    const since = performance.now() - (this.setTimes.get(name) ?? -Infinity);
    if (!waiting && since >= gap) {
      this.setTimes.set(name, performance.now());
      return this.sendControl(req, onReply);
    }
    if (waiting) {
      waiting.req = req;
      waiting.onReply = onReply;
      return 0;
    }
    const timer = setTimeout(() => {
      const w = this.setWaiting.get(name);
      this.setWaiting.delete(name);
      if (!w) return;
      this.setTimes.set(name, performance.now());
      this.sendControl(w.req, w.onReply);
    }, gap - since);
    this.setWaiting.set(name, { req, onReply, timer });
    return 0;
  }

  private canControl(req: ControlRequest): boolean {
    if (!this.ready || this.state !== 'open' || this.ended || this.session?.state === 'ended'
      || this.ws?.readyState !== WebSocket.OPEN
      || (this.hub && (!this.attached || this.session?.id !== this.attached))) return false;
    if (req.op === 'interpret' && (!this.capabilities.includes(CAP.interpretation)
      || (this.hub && !this.session?.capabilities?.includes(CAP.interpretation)))) return false;
    if (req.op === 'interpret' && INTERPRETATION_READS.has(req.interpretation?.method ?? '')) return true;
    return this.controlAccess().allowed;
  }

  private sendControl(req: ControlRequest, onReply?: (reply: ControlReplyMsg) => void): number | null {
    if (!this.canControl(req)) return null;
    const id = this.nextRequest++;
    if (onReply) this.replies.set(id, { op: req.op, name: req.name, notify: onReply });
    try {
      this.send({ ...req, type: 'control', request_id: id });
    } catch (error) {
      this.replies.delete(id);
      throw error;
    }
    return id;
  }

  private failControlReplies(): void {
    for (const w of this.setWaiting.values()) clearTimeout(w.timer);
    this.setWaiting.clear();
    const replies = this.replies;
    this.replies = new Map();
    for (const [id, { op, name, notify }] of replies) {
      try {
        notify({ type: 'control_reply', request_id: id, op, name, status: 'error',
          error: { code: 'not_attached', message: 'The run connection closed.' } });
      } catch (error) {
        console.error('caliper-view control reply listener', error);
      }
    }
  }

  /** The session changed or went: its controls and selections go too. */
  private dropSessionState(): void {
    const had = this.controls !== null || this.selections.size > 0;
    this.controls = null;
    this.selections.clear();
    this.audioSnapshots.clear();
    this.failControlReplies();
    if (had) emit(this.listeners, 'onControls', null);
  }

  // --- connection -----------------------------------------------------------

  private open(): void {
    this.stopTimers();
    this.ready = false;
    this.welcomed = false;
    this.localFailure = null;
    this.bytesQueued = 0;
    this.helloEnd = null;
    this.handshakeDeadline = null;
    this.ping = null;
    this.hub = false;
    this.attached = null;
    this.attachSent = null;
    this.capabilities = [];
    this.controlFlag = false;
    this.dropSessionState();
    for (const s of this.subs.values()) s.sent = false;
    let ws: WebSocket;
    try {
      ws = new WebSocket(this.src);
    } catch (e) {
      console.error('caliper-view: cannot open', e);
      this.ended = true;
      this.setState('ended');
      return;
    }
    ws.binaryType = 'arraybuffer';
    this.ws = ws;
    ws.onopen = () => {
      if (ws !== this.ws) return;
      const wasReconnecting = this.retries > 0;
      this.retries = 0;
      this._nextRetryDelayMs = null;
      // 3.1: this viewer shows controls and draws linked selections.
      // 3.2 draft: scenes, so that the producer lists its scene views; audio only when explicitly opted in.
      const caps = [CAP.controls, CAP.selection, CAP.textParams, CAP.interpretation, CAP.finishedRuns, CAP_SCENES];
      if (this.wantAudio) caps.push(CAP_AUDIO);
      try {
        this.helloEnd = this.send({
          type: 'hello', role: 'viewer', capabilities: caps, software: { name: 'caliper-view', version: VERSION },
        });
      } catch {
        this.helloEnd = null;
      }
      if (this.helloEnd === null) {
        this.failConnection(ws, 'Could not send HELLO.');
        return;
      }
      this.startTimers();
      if (wasReconnecting) emit(this.listeners, 'onStatus', this.state);
    };
    ws.onmessage = (ev) => {
      if (ws !== this.ws || ws.readyState !== WebSocket.OPEN) return;
      if (!(ev.data instanceof ArrayBuffer)) {
        ws.close(CLOSE.unsupportedData);
        return;
      }
      this.receive(ev.data);
    };
    ws.onclose = (ev) => {
      if (ws !== this.ws) return;
      this.ws = null;
      this.ready = false;
      this.stopTimers();
      if (this.closedByUs) return;
      if (this.localFailure) console.warn('caliper-view:', this.localFailure, `WebSocket close code ${ev.code}`);
      if (this.ended || FINAL_CODES.has(ev.code)) {
        this.ended = true;
        this.setState('ended');
        this.failControlReplies();
        return;
      }
      const delay = Math.min(RECONNECT_CAP_MS, RECONNECT_BASE_MS * 2 ** Math.min(this.retries++, 20));
      this._nextRetryDelayMs = delay;
      this.state = 'connecting';
      this.retryTimer = setTimeout(() => {
        this.retryTimer = null;
        this._nextRetryDelayMs = null;
        if (!this.closedByUs && !this.ended) {
          emit(this.listeners, 'onStatus', this.state);
          this.open();
        }
      }, delay);
      emit(this.listeners, 'onStatus', this.state);
      this.failControlReplies();
    };
  }

  private startTimers(): void {
    this.stopTimers();
    this.timer = setInterval(() => {
      const ws = this.ws;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      const now = performance.now();
      // The browser reports bytes still queued. Locate the end of each tracked
      // frame even when later messages are still in the queue.
      // Inbound frames become observable only in their message callbacks.
      const transmitted = this.bytesQueued - ws.bufferedAmount;
      if (!this.welcomed) {
        if (this.helloEnd !== null && transmitted >= this.helloEnd) {
          this.helloEnd = null;
          this.handshakeDeadline = now + LIMITS.handshakeTimeoutMs;
        }
        if (this.handshakeDeadline !== null && now >= this.handshakeDeadline) {
          this.failConnection(ws, 'The peer did not complete the handshake.', CLOSE.handshakeTimeout);
        }
      } else if (this.ping) {
        if (this.ping.deadline === null && transmitted >= this.ping.end) {
          this.nextPingAt = now + LIMITS.pingIntervalMs;
          this.ping.deadline = now + LIMITS.pongTimeoutMs;
        }
        if (this.ping.deadline !== null && now >= this.ping.deadline) {
          this.failConnection(ws, 'The peer did not answer the ping.', CLOSE.idleTimeout);
        }
      } else if (now >= this.nextPingAt) {
        const nonce = this.nextNonce;
        this.nextNonce = (nonce + 1) >>> 0;
        const end = this.send({ type: 'ping', nonce });
        if (end !== null) this.ping = { nonce, end, deadline: null };
      }
    }, 1000);
  }

  private failConnection(ws: WebSocket, reason: string, code?: number): void {
    this.localFailure = reason;
    if (code === undefined) ws.close();
    else ws.close(code, reason);
  }

  private stopTimers(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    if (this.retryTimer) clearTimeout(this.retryTimer);
    this.retryTimer = null;
    this._nextRetryDelayMs = null;
  }

  private send(msg: Message): number | null {
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN) return null;
    const frame = encode(msg) as Uint8Array<ArrayBuffer>;
    ws.send(frame);
    this.bytesQueued += frame.byteLength;
    return this.bytesQueued;
  }

  private setState(s: ConnectionState): void {
    if (this.state === s) return;
    this.state = s;
    emit(this.listeners, 'onStatus', s);
  }

  private sendSub(sub: number): void {
    const s = this.subs.get(sub);
    const v = s && this.views.find((x) => x.name === s.view);
    if (!s || !v || !this.ready) return;
    s.sent = true;
    s.viewId = v.id;
    s.subscribeId = this.nextRequest++;
    this.send({ type: 'subscribe', sub, view: s.view, request_id: s.subscribeId, data_view: s.dataView });
  }

  private setSession(info: SessionIdentity): void {
    const changed = JSON.stringify(info) !== JSON.stringify(this.session);
    this.session = info;
    if (changed) emit(this.listeners, 'onSession', info);
  }

  private becomeReady(): void {
    this.ready = true;
    this.setState('open');
  }

  // --- messages -------------------------------------------------------------

  private receive(buf: ArrayBuffer): void {
    let msg;
    try {
      msg = decode(buf);
    } catch (e) {
      if (e instanceof WireError) {
        console.error('caliper-view:', e.message);
        this.ws?.close(e.closeCode);
      } else if (e instanceof MessageError) {
        console.warn('caliper-view:', e.message);
        this.send({ type: 'error', code: e.code, message: e.message, fatal: false, in_reply_to: e.messageType || undefined });
      } else {
        throw e;
      }
      return;
    }
    switch (msg.type) {
      case 'welcome':
        // The server sends SESSIONS next, and VIEWS once this viewer is attached.
        this.hub = msg.role === 'hub';
        this.welcomed = true;
        this.nextPingAt = performance.now() + LIMITS.pingIntervalMs;
        this.capabilities = msg.capabilities;
        this.controlFlag = msg.control === true;
        if (msg.session) this.setSession(msg.session);
        break;
      case 'sessions': {
        this.sessions = msg.sessions;
        const mine = this.attached && this.sessions.find((s) => s.id === this.attached);
        if (mine) {
          this.setSession(mine);
          if (mine.state === 'ended') this.failControlReplies();
          break;
        }
        // A server with one live session attaches a new viewer to it; a viewer
        // chooses only when it was told to, or when there are several.
        const live = this.sessions.filter((s) => s.state === 'live');
        const wanted = this.wantSession ? this.sessions.find((s) => s.id === this.wantSession) : undefined;
        const pick = wanted ?? (live.length > 1 ? live.reduce((a, b) => (b.start_unix_ms > a.start_unix_ms ? b : a)) : undefined);
        if (pick && pick.id !== this.attachSent) {
          this.attachSent = pick.id;
          this.send({ type: 'attach', session: pick.id });
        }
        break;
      }
      case 'views': {
        // A viewer drops its controls and selections when VIEWS names another session or none.
        if ((msg.session ?? null) !== this.attached) {
          this.attached = msg.session ?? null;
          this.ready = false;
          this.dropSessionState();
        }
        const info = this.attached ? this.sessions.find((s) => s.id === this.attached) : undefined;
        if (info) this.setSession(info);
        this.views = this.attached || !this.hub ? msg.views : [];
        const ids = new Map(this.views.map((v) => [v.name, v.id]));
        // A producer ends the subscriptions of a view that disappears or is re-created.
        for (const s of this.subs.values()) if (ids.get(s.view) !== s.viewId) s.sent = false;
        if (this.views.length || this.attached) this.becomeReady();
        emit(this.listeners, 'onViews', this.views);
        for (const [sub, s] of this.subs) if (!s.sent) this.sendSub(sub);
        break;
      }
      case 'snapshot':
        if (msg.kind === KIND_AUDIO) {
          if (!this.wantAudio) break;
          if (this.subs.has(msg.sub)) {
            this.audioSnapshots.set(msg.view, msg);
            emit(this.listeners, 'onSnapshot', msg);
          }
          break;
        }
        if (this.subs.has(msg.sub)) emit(this.listeners, 'onSnapshot', msg);
        break;
      case 'series':
        if (this.subs.has(msg.sub)) emit(this.listeners, 'onSeries', msg);
        break;
      case 'view_reply': {
        const s = this.subs.get(msg.sub);
        if (!s) break;
        // A failed SUBSCRIBE leaves no subscription; it is sent again when the views change.
        if (msg.error && msg.request_id === s.subscribeId) s.sent = false;
        emit(this.listeners, 'onReply', msg);
        break;
      }
      case 'controls': {
        let next = msg;
        if (msg.interventions && msg.interventions.points === undefined) {
          next = {
            ...msg,
            interventions: { ...msg.interventions, points: this.controls?.interventions?.points ?? [] },
          };
        }
        this.controls = next;
        emit(this.listeners, 'onControls', next);
        break;
      }
      case 'control_reply': {
        const cb = this.replies.get(msg.request_id);
        // A queued run is answered once more, with its result.
        if (msg.status !== 'queued') this.replies.delete(msg.request_id);
        cb?.notify(msg);
        break;
      }
      case 'selection':
        this.selections.set(msg.space, msg);
        emit(this.listeners, 'onSelection', msg);
        break;
      case 'ping':
        this.send({ type: 'pong', nonce: msg.nonce });
        break;
      case 'pong': {
        const ping = this.ping;
        if (ping && msg.nonce === ping.nonce && this.ws && this.bytesQueued - this.ws.bufferedAmount >= ping.end) {
          if (ping.deadline === null) this.nextPingAt = performance.now() + LIMITS.pingIntervalMs;
          this.ping = null;
        }
        break;
      }
      case 'error':
        emit(this.listeners, 'onError', msg);
        break;
      case 'bye':
        this.ended = true;
        this.failControlReplies();
        break;
      default:
        break;
    }
  }
}

// --- one client per src -------------------------------------------------------

const shared = new Map<string, { client: SocketClient | ReplaySource; refs: number; timer: ReturnType<typeof setTimeout> | null }>();

function sharedKey(src: string): string {
  return isStreamUrl(src) ? src : resolvePageUrl(src);
}

/** The shared client of src, connected. Elements with the same src share it. */
export function connect(src: string): StreamClient {
  return acquire(src);
}

/** Takes a reference on the shared client of src (released with release()). */
export function acquire(src: string): StreamClient {
  const key = sharedKey(src);
  let e = shared.get(key);
  if (!e || e.client.state === 'ended') {
    const client = isStreamUrl(src) ? new SocketClient(src) : new ReplaySource(key);
    e = { client, refs: 0, timer: null };
    shared.set(key, e);
  }
  e.refs++;
  if (e.timer) {
    clearTimeout(e.timer);
    e.timer = null;
  }
  e.client.connect();
  return e.client;
}

/** Drops a reference; the client closes shortly after the last one goes. */
export function release(src: string): void {
  const key = sharedKey(src);
  const e = shared.get(key);
  if (!e) return;
  e.refs = Math.max(0, e.refs - 1);
  if (e.refs === 0 && !e.timer) {
    e.timer = setTimeout(() => {
      if (e.refs === 0 && shared.get(key) === e) {
        shared.delete(key);
        e.client.close();
      }
    }, 2000);
  }
}
