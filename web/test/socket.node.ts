import assert from 'node:assert/strict';
import test, { type TestContext } from 'node:test';
import { RECONNECT_BASE_MS, RECONNECT_CAP_MS, SocketClient } from '../src/client/socket.js';
import type { ConnectionState } from '../src/client/stream.js';
import { sendControl } from '../src/controls/run.js';
import { decode, encode, MessageError } from '../src/protocol/codec.js';
import { CAP, CAP_AUDIO, CLOSE, KIND_AUDIO, LIMITS, type ControlMsg, type ControlReplyMsg, type InterpretationRequest, type Message, type SnapshotMsg } from '../src/protocol/messages.js';

// Exercise the public client through encoded peer frames without a network.
class PeerSocket {
  static readonly OPEN = 1;
  static current: PeerSocket;
  static instances: PeerSocket[] = [];
  readyState = 1;
  binaryType = '';
  onopen?: () => void;
  onmessage?: (event: { data: ArrayBuffer }) => void;
  onclose?: (event: { code: number; reason?: string }) => void;
  sent: Message[] = [];
  failSend = false;
  holdOutput = false;
  holdClose = false;
  bufferedAmount = 0;
  lastClose: { code: number; reason: string } | null = null;

  constructor() {
    PeerSocket.current = this;
    PeerSocket.instances.push(this);
  }
  send(bytes: Uint8Array): void {
    if (this.failSend) throw new Error('Socket send failed');
    if (this.holdOutput) this.bufferedAmount += bytes.byteLength;
    this.sent.push(decode(bytes) as Message);
  }
  close(code: number = CLOSE.normal, reason = ''): void {
    this.lastClose = { code, reason };
    if (this.holdClose) this.readyState = 2;
    else this.finishClose(code, reason);
  }
  finishClose(code: number, reason = ''): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }
  receive(message: Message): void {
    this.onmessage?.({ data: Uint8Array.from(encode(message)).buffer });
  }
}

const caps = [CAP.controls, CAP.interpretation];
const reads: InterpretationRequest[] = [
  { version: 1, method: 'feature.dictionary', params: {} },
  { version: 1, method: 'feature.show', params: { node: 1 } },
  { version: 1, method: 'feature.examples', params: { layer: 0, feature: 1, limit: 2 } },
  { version: 1, method: 'trace.status', params: {} },
  { version: 1, method: 'trace.read', params: { node_offset: 0, node_limit: 8 } },
];
const read = { op: 'interpret', interpretation: reads[3] } as const;
function connected(t: TestContext, {
  serverCaps = caps, sessionCaps = caps, hub = true, control = true, controls = true, ready = true,
}: { serverCaps?: readonly string[]; sessionCaps?: readonly string[]; hub?: boolean; control?: boolean; controls?: boolean; ready?: boolean } = {}) {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'WebSocket');
  Object.defineProperty(globalThis, 'WebSocket', { configurable: true, value: PeerSocket });
  const client = new SocketClient('ws://localhost/v3/stream');
  t.after(() => {
    client.close();
    if (original) Object.defineProperty(globalThis, 'WebSocket', original);
    else Reflect.deleteProperty(globalThis, 'WebSocket');
  });
  client.connect();
  const peer = PeerSocket.current;
  peer.onopen?.();
  const session = { id: 'fixture', script: 'fixture.py', pid: 1, start_unix_ms: 1, state: 'live' as const, views: 0, capabilities: [...sessionCaps] };
  peer.receive({ type: 'welcome', role: hub ? 'hub' : 'producer', capabilities: [...serverCaps], control, minor: 2, session });
  if (hub) peer.receive({ type: 'sessions', sessions: [session] });
  if (ready) peer.receive({ type: 'views', session: session.id, views: [] });
  if (controls) peer.receive({ type: 'controls', run: { state: 'running' }, params: [], actions: [] });
  assert.equal(peer.sent.some((m) => m.type === 'error'), false);
  assert.equal(client.controlAccess().allowed, control && controls && ready
    && serverCaps.includes(CAP.controls) && (!hub || sessionCaps.includes(CAP.controls)));
  return { client, peer, session };
}

test('Socket Interpretation Handshake and Payloads', (t) => {
  const { client, peer } = connected(t);
  const hello = peer.sent[0];
  assert.equal(hello.type, 'hello');
  if (hello.type === 'hello') {
    assert.ok(hello.capabilities.includes(CAP.interpretation));
    assert.ok(hello.capabilities.includes(CAP.finishedRuns));
  }
  const requests: InterpretationRequest[] = [
    { version: 1, method: 'trace.status', params: {} },
    { version: 1, method: 'trace.run', params: { prompt: 'é\nnext', max_targets: 8 } },
    { version: 1, method: 'feature.examples', params: { node: 3, limit: 2 } },
    { version: 1, method: 'trace.read', params: { node_offset: 2, node_limit: 8 } },
  ];
  for (const interpretation of requests) {
    const id = client.control({ op: 'interpret', interpretation });
    assert.ok(id && id > 0);
    const sent = peer.sent.at(-1);
    assert.equal(sent?.type, 'control');
    if (sent?.type === 'control') {
      assert.equal(sent.request_id, id);
      assert.deepEqual(sent.interpretation, interpretation);
    }
  }
});

test('Socket Read-Only Queued Callbacks and Final Results', (t) => {
  const { client, peer } = connected(t, { control: false });
  const replies: ControlReplyMsg[] = [];
  const id = client.control({ op: 'interpret', interpretation: { version: 1, method: 'trace.status', params: {} } }, (r) => replies.push(r))!;
  peer.receive({ type: 'control_reply', request_id: id, op: 'interpret', status: 'queued' });
  peer.receive({ type: 'control_reply', request_id: id, op: 'interpret', status: 'ok', result: { state: 'done', nodes: [1, 2] } });
  peer.receive({ type: 'control_reply', request_id: id, op: 'interpret', status: 'ok', result: {} });
  assert.deepEqual(replies.map((r) => r.status), ['queued', 'ok']);
  assert.deepEqual(replies[1].result, { state: 'done', nodes: [1, 2] });
});

for (const [label, serverCaps, sessionCaps, hub] of [
  ['Hub Capability', [CAP.controls], caps, true],
  ['Producer Capability', caps, [CAP.controls], true],
  ['Direct Producer Capability', [CAP.controls], caps, false],
] as const) {
  test(`Socket Interpretation Requires ${label}`, (t) => {
    const { client, peer } = connected(t, { serverCaps, sessionCaps, hub });
    const before = peer.sent.length;
    assert.equal(client.control({ op: 'interpret', interpretation: { version: 1, method: 'trace.status', params: {} } }), null);
    assert.equal(peer.sent.length, before);
    assert.ok(client.control({ op: 'pause' }));
    assert.equal(peer.sent.at(-1)?.type, 'control');
  });
}

test('Socket Direct Producer Interpretation', (t) => {
  const { client, peer } = connected(t, { sessionCaps: [], hub: false });
  const interpretation = { version: 1, method: 'trace.status', params: {} } as const;
  assert.ok(client.control({ op: 'interpret', interpretation }));
  const sent = peer.sent.at(-1);
  if (sent?.type === 'control') assert.deepEqual(sent.interpretation, interpretation);
  else assert.fail('Expected a control frame');
});

for (const hub of [false, true]) {
  for (const controls of [false, true]) {
    test(`Socket ${hub ? 'Hub' : 'Direct'} Read-Only Reads ${controls ? 'With' : 'Without'} Controls`, (t) => {
      const { client, peer } = connected(t, { hub, control: false, controls,
        serverCaps: controls ? caps : [CAP.interpretation],
        sessionCaps: controls ? caps : [CAP.interpretation] });
      // Check the public entry and the deferred-send gate independently.
      for (const method of ['control', 'sendControl'] as const) {
        for (const interpretation of reads) {
          let calls = 0;
          const id = client[method]({ op: 'interpret', interpretation }, () => calls++);
          assert.ok(id && id > 0);
          const sent = peer.sent.at(-1);
          if (sent?.type !== 'control') assert.fail('Expected a control frame');
          assert.equal(sent.request_id, id);
          assert.equal(sent.op, 'interpret');
          assert.deepEqual(sent.interpretation, interpretation);
          peer.receive({ type: 'control_reply', request_id: id, op: 'interpret', status: 'ok', result: {} });
          assert.equal(calls, 1);
        }
      }
      assert.equal(client.controlAccess().allowed, false);
    });
  }

  test(`Socket ${hub ? 'Hub' : 'Direct'} Read-Only Change Rejection`, (t) => {
    const { client, peer } = connected(t, { hub, control: false });
    const changes: Omit<ControlMsg, 'type' | 'request_id'>[] = [
      { op: 'interpret', interpretation: { version: 1, method: 'trace.run', params: { prompt: 'test' } } },
      { op: 'pause' }, { op: 'resume' }, { op: 'step', count: 1 },
      { op: 'set', name: 'rate', value: 1 }, { op: 'run', name: 'action' },
      { op: 'intervene', intervene: { clear_all: true } },
      { op: 'interpret' },
      // Future methods must not gain read permission by their prefix.
      { op: 'interpret', interpretation: { version: 1, method: 'feature.change', params: {} } as unknown as InterpretationRequest },
    ];
    const before = peer.sent.length;
    let calls = 0;
    for (const method of ['control', 'sendControl'] as const) {
      for (const change of changes) assert.equal(client[method](change, () => calls++), null);
    }
    assert.equal(peer.sent.length, before);
    peer.receive({ type: 'control_reply', request_id: 1, op: 'interpret', status: 'ok', result: {} });
    assert.equal(calls, 0);
    assert.equal(client.control(read), 1);
  });

  test(`Socket ${hub ? 'Hub' : 'Direct'} Read Readiness`, (t) => {
    const { client, peer, session } = connected(t, { hub, control: false, ready: false });
    const before = peer.sent.length;
    assert.equal(client.control(read), null);
    assert.equal(client['sendControl'](read), null);
    assert.equal(peer.sent.length, before);
    peer.receive({ type: 'views', session: session.id, views: [] });
    assert.ok(client.control(read));
    peer.readyState = 2;
    const sent = peer.sent.length;
    assert.equal(client.control(read), null);
    assert.equal(client['sendControl'](read), null);
    assert.equal(peer.sent.length, sent);
    peer.close(CLOSE.normal);
    assert.equal(client.control(read), null);
    assert.equal(client['sendControl'](read), null);
  });
}

for (const [label, serverCaps, sessionCaps, hub] of [
  ['Hub', [CAP.controls], caps, true],
  ['Hub Session', caps, [CAP.controls], true],
  ['Direct', [CAP.controls], caps, false],
] as const) {
  test(`Socket Read-Only ${label} Capability Rejection`, (t) => {
    const { client, peer } = connected(t, { serverCaps, sessionCaps, hub, control: false });
    const before = peer.sent.length;
    let calls = 0;
    for (const method of ['control', 'sendControl'] as const) {
      for (const interpretation of reads) {
        assert.equal(client[method]({ op: 'interpret', interpretation }, () => calls++), null);
      }
    }
    assert.equal(peer.sent.length, before);
    peer.receive({ type: 'control_reply', request_id: 1, op: 'interpret', status: 'ok', result: {} });
    assert.equal(calls, 0);
  });
}

test('Socket Read-Only Session Callback Isolation', (t) => {
  const { client, peer, session } = connected(t, { control: false });
  let calls = 0;
  const oldId = client.control(read, () => calls++)!;
  peer.receive({ type: 'views', views: [] });
  assert.equal(calls, 1);
  const before = peer.sent.length;
  assert.equal(client.control(read), null);
  assert.equal(client['sendControl'](read), null);
  assert.equal(peer.sent.length, before);
  peer.receive({ type: 'control_reply', request_id: oldId, op: 'interpret', status: 'ok', result: {} });
  assert.equal(calls, 1);
  const nextSession = { ...session, id: 'next' };
  peer.receive({ type: 'sessions', sessions: [nextSession] });
  peer.receive({ type: 'views', session: nextSession.id, views: [] });
  const id = client.control(read, () => calls++)!;
  assert.ok(id > oldId);
  peer.receive({ type: 'control_reply', request_id: oldId, op: 'interpret', status: 'ok', result: {} });
  peer.receive({ type: 'control_reply', request_id: id, op: 'interpret', status: 'error', error: { code: 'refused' } });
  peer.receive({ type: 'control_reply', request_id: id, op: 'interpret', status: 'ok', result: {} });
  assert.equal(calls, 2);
  peer.receive({ type: 'sessions', sessions: [{ ...nextSession, state: 'ended' }] });
  assert.equal(client.control(read), null);
  assert.equal(client['sendControl'](read), null);
});

test('Socket Read-Only Attached Session Capabilities', (t) => {
  const { client, peer, session } = connected(t, { control: false });
  peer.receive({ type: 'views', session: 'next', views: [] });
  const before = peer.sent.length;
  assert.equal(client.control(read), null);
  assert.equal(client['sendControl'](read), null);
  peer.receive({ type: 'sessions', sessions: [{ ...session, id: 'next', capabilities: [CAP.controls] }] });
  assert.equal(client.control(read), null);
  assert.equal(client['sendControl'](read), null);
  assert.equal(peer.sent.length, before);
  peer.receive({ type: 'sessions', sessions: [{ ...session, id: 'next' }] });
  assert.ok(client.control(read));
  assert.ok(client['sendControl'](read));
});

test('Socket Read-Only Encoding and Send Callback Cleanup', (t) => {
  const { client, peer } = connected(t, { control: false });
  let calls = 0;
  assert.throws(() => client.control({ op: 'interpret', interpretation: {
    version: 1, method: 'feature.show', params: { node: -1 },
  } }, () => calls++), MessageError);
  peer.failSend = true;
  assert.throws(() => client.control(read, () => calls++), /Socket send failed/);
  peer.failSend = false;
  for (const id of [1, 2]) {
    peer.receive({ type: 'control_reply', request_id: id, op: 'interpret', status: 'ok', result: {} });
  }
  assert.equal(calls, 0);
  assert.equal(client.control(read, () => calls++), 3);
  client.close();
  peer.receive({ type: 'control_reply', request_id: 3, op: 'interpret', status: 'ok', result: {} });
  assert.equal(calls, 1);
  assert.equal(client.control(read), null);
  assert.equal(client['sendControl'](read), null);
});

test('Socket settles Stop on connection loss and a new Stop after reconnect', async (t) => {
  const { client, peer, session } = connected(t);
  const publishPausing = (target: PeerSocket) => target.receive({
    type: 'controls', run: { state: 'pausing' }, params: [],
    actions: [{ name: 'save', running: false, queued: false }],
  });
  publishPausing(peer);
  const actionReplies: ControlReplyMsg[] = [];
  const action = sendControl(client, { op: 'run', name: 'save' }, (reply) => actionReplies.push(reply));
  const queued = peer.sent.at(-1);
  if (queued?.type !== 'control') assert.fail('Expected action control');
  assert.equal(queued.op, 'run');
  peer.receive({ type: 'control_reply', request_id: queued.request_id, op: 'run', name: 'save', status: 'queued' });
  assert.deepEqual(actionReplies.map((reply) => reply.status), ['queued']);

  const replies: ControlReplyMsg[] = [];
  let stopSettled = false;
  const stop = sendControl(client, { op: 'resume' }, (reply) => replies.push(reply)).then((reply) => {
    stopSettled = true;
    return reply;
  });
  const sent = peer.sent.at(-1);
  if (sent?.type !== 'control') assert.fail('Expected Stop control');
  assert.equal(sent.op, 'resume');
  await Promise.resolve();
  assert.equal(stopSettled, false);
  assert.equal(replies.length, 0);
  peer.finishClose(1006);
  assert.deepEqual(actionReplies.map((reply) => reply.status), ['queued', 'error']);
  assert.deepEqual(replies.map((reply) => reply.status), ['error']);

  client.retryNow();
  const replacement = PeerSocket.current;
  assert.notEqual(replacement, peer);
  replacement.onopen?.();
  replacement.receive({ type: 'welcome', role: 'hub', capabilities: [...caps], control: true, minor: 2, session });
  replacement.receive({ type: 'sessions', sessions: [session] });
  replacement.receive({ type: 'views', session: session.id, views: [] });
  publishPausing(replacement);
  const lostAction = await action;
  assert.equal(lostAction?.status, 'error');
  assert.equal(lostAction?.error?.code, 'not_attached');
  assert.equal(lostAction?.request_id, queued.request_id);
  assert.equal(lostAction?.name, 'save');
  const failed = await stop;
  assert.equal(failed?.error?.code, 'not_attached');
  assert.equal(failed?.request_id, sent.request_id);

  const next = sendControl(client, { op: 'resume' });
  const active = replacement.sent.at(-1);
  if (active?.type !== 'control') assert.fail('Expected Stop control after reconnect');
  assert.ok(active.request_id > sent.request_id);
  replacement.receive({ type: 'control_reply', request_id: active.request_id, op: 'resume', status: 'ok' });
  const completed = await next;
  assert.equal(completed?.status, 'ok');
  assert.equal(completed?.request_id, active.request_id);
  assert.equal(replies.length, 1);
  assert.equal(actionReplies.length, 2);
});

test('Socket Encoding Failure Removes the Callback and Permits the Next Request', (t) => {
  const { client, peer } = connected(t);
  let calls = 0;
  const before = peer.sent.length;
  assert.throws(() => client.control({ op: 'interpret' }, () => calls++), MessageError);
  assert.equal(peer.sent.length, before);
  // A reply for the rejected request must not reach its discarded callback.
  peer.receive({ type: 'control_reply', request_id: 1, op: 'interpret', status: 'error', error: { code: 'bad_request' } });
  assert.equal(calls, 0);
  const id = client.control({ op: 'interpret', interpretation: { version: 1, method: 'trace.status', params: {} } }, () => calls++);
  assert.equal(id, 2);
  peer.receive({ type: 'control_reply', request_id: id!, op: 'interpret', status: 'ok', result: {} });
  assert.equal(calls, 1);
});

test('Socket Send Failure Removes the Callback', (t) => {
  const { client, peer } = connected(t);
  let calls = 0;
  peer.failSend = true;
  assert.throws(() => client.control({ op: 'pause' }, () => calls++), /Socket send failed/);
  peer.failSend = false;
  peer.receive({ type: 'control_reply', request_id: 1, op: 'pause', status: 'ok' });
  assert.equal(calls, 0);
});

interface PendingTimer {
  id: number;
  fn: () => void;
  delay: number;
}

function withFakeTimers(t: TestContext) {
  const origWs = Object.getOwnPropertyDescriptor(globalThis, 'WebSocket');
  const origSetTimeout = globalThis.setTimeout;
  const origClearTimeout = globalThis.clearTimeout;
  const origSetInterval = globalThis.setInterval;
  const origClearInterval = globalThis.clearInterval;
  let nextId = 1;
  const timeouts = new Map<number, PendingTimer>();
  const intervals = new Map<number, PendingTimer>();
  const scheduledDelays: number[] = [];

  PeerSocket.instances = [];
  Object.defineProperty(globalThis, 'WebSocket', { configurable: true, value: PeerSocket });
  (globalThis as unknown as { setTimeout: unknown }).setTimeout = (fn: () => void, delay = 0) => {
    const id = nextId++;
    timeouts.set(id, { id, fn, delay });
    scheduledDelays.push(delay);
    return id as unknown as ReturnType<typeof setTimeout>;
  };
  (globalThis as unknown as { clearTimeout: unknown }).clearTimeout = (id: unknown) => {
    timeouts.delete(Number(id));
  };
  (globalThis as unknown as { setInterval: unknown }).setInterval = (fn: () => void, delay = 0) => {
    const id = nextId++;
    intervals.set(id, { id, fn, delay });
    return id as unknown as ReturnType<typeof setInterval>;
  };
  (globalThis as unknown as { clearInterval: unknown }).clearInterval = (id: unknown) => {
    intervals.delete(Number(id));
  };

  t.after(() => {
    globalThis.setTimeout = origSetTimeout;
    globalThis.clearTimeout = origClearTimeout;
    globalThis.setInterval = origSetInterval;
    globalThis.clearInterval = origClearInterval;
    if (origWs) Object.defineProperty(globalThis, 'WebSocket', origWs);
    else Reflect.deleteProperty(globalThis, 'WebSocket');
  });

  const fireNextTimeout = () => {
    const first = timeouts.values().next().value as PendingTimer | undefined;
    assert.ok(first, 'Expected a pending retry timer');
    timeouts.delete(first.id);
    first.fn();
    return first;
  };

  return { timeouts, intervals, scheduledDelays, fireNextTimeout };
}

test('Socket Waits for HELLO Transmission Before the WELCOME Deadline', (t) => {
  const timers = withFakeTimers(t);
  let now = 0;
  t.mock.method(performance, 'now', () => now);
  const client = new SocketClient('ws://localhost/v3/stream');
  t.after(() => client.close());
  client.connect();
  const peer = PeerSocket.current;
  peer.holdOutput = true;
  peer.onopen?.();
  assert.equal(peer.sent.at(-1)?.type, 'hello');
  const timer = timers.intervals.values().next().value;
  assert.ok(timer);

  now += LIMITS.handshakeTimeoutMs;
  timer.fn();
  assert.equal(peer.lastClose, null);
  peer.holdOutput = false;
  peer.bufferedAmount = 0;
  timer.fn();
  now += LIMITS.handshakeTimeoutMs;
  timer.fn();
  assert.deepEqual(peer.lastClose, {
    code: CLOSE.handshakeTimeout, reason: 'The peer did not complete the handshake.',
  });
});

test('Socket Reports HELLO Send Failure Without Starting the WELCOME Wait', (t) => {
  const timers = withFakeTimers(t);
  const diagnostic = t.mock.method(console, 'warn', () => {});
  const client = new SocketClient('ws://localhost/v3/stream');
  t.after(() => client.close());
  client.connect();
  const peer = PeerSocket.current;
  peer.failSend = true;
  peer.holdClose = true;
  peer.onopen?.();
  assert.ok(peer.lastClose);
  assert.equal(peer.sent.length, 0);
  assert.equal(timers.intervals.size, 0);
  peer.finishClose(1006, 'untrusted peer text');
  assert.deepEqual(diagnostic.mock.calls.map((call) => call.arguments), [
    ['caliper-view:', 'Could not send HELLO.', 'WebSocket close code 1006'],
  ]);
  assert.equal(client.reconnecting, true);
});

test('Socket Heartbeat Stays Open Before Attachment and Requires the Matching Pong', (t) => {
  const timers = withFakeTimers(t);
  let now = 0;
  t.mock.method(performance, 'now', () => now);
  const client = new SocketClient('ws://localhost/v3/stream');
  t.after(() => client.close());
  client.connect();
  const peer = PeerSocket.current;
  peer.onopen?.();
  peer.receive({ type: 'welcome', role: 'hub', capabilities: [], minor: 2 });
  const timer = timers.intervals.values().next().value;
  assert.ok(timer);

  peer.holdOutput = true;
  now += LIMITS.pingIntervalMs;
  timer.fn();
  const first = peer.sent.at(-1);
  assert.ok(first?.type === 'ping');
  // A later PONG remains queued when the earlier PING leaves.
  peer.receive({ type: 'ping', nonce: first.nonce });
  const later = peer.sent.at(-1);
  assert.ok(later?.type === 'pong');

  now += LIMITS.pongTimeoutMs;
  timer.fn();
  assert.equal(peer.lastClose, null);
  peer.bufferedAmount = encode(later).byteLength;
  timer.fn();
  now += LIMITS.pongTimeoutMs;
  peer.receive({ type: 'pong', nonce: first.nonce });
  peer.holdOutput = false;
  peer.bufferedAmount = 0;
  timer.fn();

  const second = peer.sent.at(-1);
  assert.ok(second?.type === 'ping');
  assert.notEqual(second.nonce, first.nonce);
  timer.fn();
  peer.receive({ type: 'pong', nonce: first.nonce });
  now += LIMITS.pongTimeoutMs;
  timer.fn();
  assert.deepEqual(peer.lastClose, {
    code: CLOSE.idleTimeout, reason: 'The peer did not answer the ping.',
  });
});

test('Socket Deadline Cannot Use a PONG Callback Delivered After Close Starts', (t) => {
  const timers = withFakeTimers(t);
  const diagnostic = t.mock.method(console, 'warn', () => {});
  let now = 0;
  t.mock.method(performance, 'now', () => now);
  const client = new SocketClient('ws://localhost/v3/stream');
  t.after(() => client.close());
  client.connect();
  const peer = PeerSocket.current;
  peer.onopen?.();
  peer.receive({ type: 'welcome', role: 'hub', capabilities: [], minor: 2 });
  const timer = timers.intervals.values().next().value;
  assert.ok(timer);

  now += LIMITS.pingIntervalMs;
  timer.fn();
  const ping = peer.sent.at(-1);
  assert.ok(ping?.type === 'ping');
  timer.fn();

  now += LIMITS.pongTimeoutMs;
  peer.holdClose = true;
  timer.fn();
  assert.deepEqual(peer.lastClose, {
    code: CLOSE.idleTimeout, reason: 'The peer did not answer the ping.',
  });
  peer.receive({ type: 'pong', nonce: ping.nonce });
  peer.finishClose(1006);
  assert.deepEqual(diagnostic.mock.calls.map((call) => call.arguments), [
    ['caliper-view:', 'The peer did not answer the ping.', 'WebSocket close code 1006'],
  ]);
  assert.equal(client.reconnecting, true);
});

test('Socket Reconnects Indefinitely After Initial Failures With Capped Backoff', (t) => {
  const timers = withFakeTimers(t);
  const client = new SocketClient('ws://localhost/v3/stream');
  t.after(() => client.close());

  const statuses: Array<{ state: ConnectionState; reconnecting: boolean; retryCount: number; nextDelay: number | null }> = [];
  client.listen({
    onStatus: (state) => {
      statuses.push({
        state,
        reconnecting: client.reconnecting,
        retryCount: client.retryCount,
        nextDelay: client.nextRetryDelayMs,
      });
    },
  });

  client.connect();
  assert.equal(client.state, 'connecting');
  assert.equal(client.reconnecting, false);
  assert.equal(client.retryCount, 0);
  assert.equal(client.nextRetryDelayMs, null);

  // Exceed both historical caps (3 initial tries and 10 post-open tries).
  const totalFailures = 20;
  for (let i = 0; i < totalFailures; i++) {
    const expectedDelay = Math.min(RECONNECT_CAP_MS, RECONNECT_BASE_MS * 2 ** Math.min(i, 20));
    const eventsBefore = statuses.length;
    PeerSocket.current.close(1006);
    assert.equal(client.state, 'connecting');
    assert.equal(client.reconnecting, true);
    assert.equal(client.retryCount, i + 1);
    assert.equal(client.nextRetryDelayMs, expectedDelay);
    assert.equal(statuses.length, eventsBefore + 1);
    assert.deepEqual(statuses.at(-1), {
      state: 'connecting',
      reconnecting: true,
      retryCount: i + 1,
      nextDelay: expectedDelay,
    });
    const fired = timers.fireNextTimeout();
    assert.equal(fired.delay, expectedDelay);
    assert.equal(client.reconnecting, true);
    assert.equal(client.nextRetryDelayMs, null);
  }

  assert.equal(PeerSocket.instances.length, totalFailures + 1);
  assert.deepEqual(timers.scheduledDelays.slice(0, 8), [500, 1000, 2000, 4000, 8000, 16000, 30000, 30000]);
  assert.ok(timers.scheduledDelays.every((d) => Number.isFinite(d) && d >= RECONNECT_BASE_MS && d <= RECONNECT_CAP_MS));

  // Verify very large retry counts stay finite and capped at RECONNECT_CAP_MS.
  (client as unknown as { retries: number }).retries = 10_000;
  PeerSocket.current.close(1006);
  assert.equal(client.state, 'connecting');
  assert.equal(client.nextRetryDelayMs, RECONNECT_CAP_MS);
  timers.fireNextTimeout();

  // Recovery clears reconnect state.
  PeerSocket.current.onopen?.();
  assert.equal(client.retryCount, 0);
  assert.equal(client.reconnecting, false);
  assert.equal(client.nextRetryDelayMs, null);
  PeerSocket.current.receive({ type: 'welcome', role: 'producer', capabilities: [], minor: 1 });
  PeerSocket.current.receive({ type: 'views', session: 'run-1', views: [] });
  assert.equal(client.state, 'open');
  assert.equal(client.reconnecting, false);
});

test('Socket Reconnects Indefinitely After Open Disconnects', (t) => {
  const timers = withFakeTimers(t);
  const client = new SocketClient('ws://localhost/v3/stream');
  t.after(() => client.close());

  client.connect();
  PeerSocket.current.onopen?.();
  const session = { id: 'run-1', script: 'train.py', pid: 1, start_unix_ms: 1, state: 'live' as const, views: 0 };
  PeerSocket.current.receive({ type: 'welcome', role: 'producer', capabilities: [], minor: 1, session });
  PeerSocket.current.receive({ type: 'views', session: session.id, views: [] });
  assert.equal(client.state, 'open');
  assert.equal(client.reconnecting, false);

  const transientCodes = [1006, CLOSE.idleTimeout, CLOSE.handshakeTimeout, CLOSE.serverFull];
  for (let i = 0; i < 16; i++) {
    PeerSocket.current.close(transientCodes[i % transientCodes.length]);
    assert.equal(client.state, 'connecting');
    assert.equal(client.reconnecting, true);
    assert.equal(client.retryCount, i + 1);
    const expectedDelay = Math.min(RECONNECT_CAP_MS, RECONNECT_BASE_MS * 2 ** Math.min(i, 20));
    assert.equal(client.nextRetryDelayMs, expectedDelay);
    timers.fireNextTimeout();
  }

  assert.equal(timers.scheduledDelays[0], RECONNECT_BASE_MS);
  assert.equal(timers.scheduledDelays.at(-1), RECONNECT_CAP_MS);

  PeerSocket.current.onopen?.();
  PeerSocket.current.receive({ type: 'welcome', role: 'producer', capabilities: [], minor: 1, session });
  PeerSocket.current.receive({ type: 'views', session: session.id, views: [] });
  assert.equal(client.state, 'open');
  assert.equal(client.reconnecting, false);
  assert.equal(client.retryCount, 0);
});

for (const [label, code] of [
  ['normal', CLOSE.normal],
  ['goingAway', CLOSE.goingAway],
  ['unsupportedMajor', CLOSE.unsupportedMajor],
  ['roleRefused', CLOSE.roleRefused],
  ['protocolError', CLOSE.protocolError],
] as const) {
  test(`Socket Stops Immediately on Final Close Code ${label}`, (t) => {
    const timers = withFakeTimers(t);
    const client = new SocketClient('ws://localhost/v3/stream');
    t.after(() => client.close());

    client.connect();
    const countBefore = PeerSocket.instances.length;
    PeerSocket.current.close(code);
    assert.equal(client.state, 'ended');
    assert.equal(client.reconnecting, false);
    assert.equal(client.nextRetryDelayMs, null);
    assert.equal(timers.timeouts.size, 0);

    client.retryNow();
    assert.equal(PeerSocket.instances.length, countBefore);
    assert.equal(client.state, 'ended');
  });
}

test('Socket close Cancels Pending Reconnect and Stays Ended', (t) => {
  const timers = withFakeTimers(t);
  const client = new SocketClient('ws://localhost/v3/stream');

  client.connect();
  PeerSocket.current.close(1006);
  assert.equal(client.reconnecting, true);
  assert.equal(timers.timeouts.size, 1);

  const countBefore = PeerSocket.instances.length;
  client.close();
  assert.equal(client.state, 'ended');
  assert.equal(client.reconnecting, false);
  assert.equal(client.nextRetryDelayMs, null);
  assert.equal(timers.timeouts.size, 0);

  client.retryNow();
  assert.equal(PeerSocket.instances.length, countBefore);
});

test('Socket retryNow Cancels Backoff Timer and Opens a Fresh WebSocket Immediately', (t) => {
  const timers = withFakeTimers(t);
  const client = new SocketClient('ws://localhost/v3/stream');
  t.after(() => client.close());

  const statuses: Array<{ state: ConnectionState; reconnecting: boolean; nextDelay: number | null }> = [];
  client.listen({
    onStatus: (state) => {
      statuses.push({ state, reconnecting: client.reconnecting, nextDelay: client.nextRetryDelayMs });
    },
  });

  client.connect();
  PeerSocket.current.close(1006);
  assert.equal(timers.timeouts.size, 1);
  assert.equal(client.nextRetryDelayMs, RECONNECT_BASE_MS);
  assert.equal(client.reconnecting, true);

  const socketsBefore = PeerSocket.instances.length;
  const statusesBefore = statuses.length;
  client.retryNow();

  assert.equal(timers.timeouts.size, 0);
  assert.equal(PeerSocket.instances.length, socketsBefore + 1);
  assert.equal(client.nextRetryDelayMs, null);
  assert.equal(client.reconnecting, true);
  assert.equal(statuses.length, statusesBefore + 1);
  assert.deepEqual(statuses.at(-1), { state: 'connecting', reconnecting: true, nextDelay: null });

  // Calling retryNow while a connection attempt is already in flight is a no-op.
  client.retryNow();
  assert.equal(PeerSocket.instances.length, socketsBefore + 1);

  PeerSocket.current.onopen?.();
  PeerSocket.current.receive({ type: 'welcome', role: 'producer', capabilities: [], minor: 1 });
  PeerSocket.current.receive({ type: 'views', session: 'run-1', views: [] });
  assert.equal(client.state, 'open');
  assert.equal(client.reconnecting, false);
  assert.equal(client.retryCount, 0);
});

test('Socket Audio Capability Is Off by Default and Drops Unrequested Audio Snapshots', (t) => {
  const { client, peer, session } = connected(t);
  const hello = peer.sent[0];
  assert.equal(hello.type, 'hello');
  if (hello.type === 'hello') {
    assert.equal(hello.capabilities.includes(CAP_AUDIO), false);
  }
  assert.equal(client.audioEnabled, false);

  const received: SnapshotMsg[] = [];
  client.listen({ onSnapshot: (snap) => received.push(snap) });
  peer.receive({
    type: 'views',
    session: session.id,
    views: [{
      id: 1,
      name: 'speech_audio',
      kind: KIND_AUDIO,
      sample_rate: 16000,
      sources: [{ name: 'samples', dtype: 'f32', dims: [{ name: 'frame', size: 2 }, { name: 'channel', size: 1 }] }],
      default: {},
    }],
  });
  const sub = client.subscribe('speech_audio');
  peer.receive({
    type: 'snapshot',
    sub,
    view: 'speech_audio',
    seq: 1,
    stamp_ns: 10,
    kind: KIND_AUDIO,
    data_view: {},
    sample_rate: 16000,
    shape: [2, 1],
    data: new Float32Array([0.25, -0.25]),
    flags: 0,
    vmin: 0,
    vmax: 0,
    colormap: 0,
    stats: [-0.25, 0.25, 0.25],
    axes: [],
    empty: false,
  });
  assert.equal(received.length, 0);
  assert.equal(client.audioSnapshots.size, 0);
});

test('Socket Audio Opt-In Announces CAP_AUDIO and Exposes Decoded KIND_AUDIO Snapshots', (t) => {
  const originalWs = Object.getOwnPropertyDescriptor(globalThis, 'WebSocket');
  const originalWindow = Object.getOwnPropertyDescriptor(globalThis, 'window');
  Object.defineProperty(globalThis, 'WebSocket', { configurable: true, value: PeerSocket });
  Object.defineProperty(globalThis, 'window', {
    configurable: true,
    value: { location: { search: '?token=abc&audio=1' } },
  });
  const client = new SocketClient('ws://localhost/v3/stream');
  const explicitOff = new SocketClient('ws://localhost/v3/stream', { audio: false });
  t.after(() => {
    client.close();
    explicitOff.close();
    if (originalWs) Object.defineProperty(globalThis, 'WebSocket', originalWs);
    else Reflect.deleteProperty(globalThis, 'WebSocket');
    if (originalWindow) Object.defineProperty(globalThis, 'window', originalWindow);
    else Reflect.deleteProperty(globalThis, 'window');
  });

  assert.equal(client.audioEnabled, true);
  assert.equal(explicitOff.audioEnabled, false);

  client.connect();
  const peer = PeerSocket.current;
  peer.onopen?.();
  const hello = peer.sent[0];
  assert.equal(hello.type, 'hello');
  if (hello.type === 'hello') {
    assert.equal(hello.capabilities.includes(CAP_AUDIO), true);
  }

  peer.receive({ type: 'welcome', role: 'producer', capabilities: [CAP_AUDIO], control: false, minor: 1 });
  peer.receive({
    type: 'views',
    session: 'audio-run',
    views: [{
      id: 1,
      name: 'speech_audio',
      kind: KIND_AUDIO,
      sample_rate: 16000,
      sources: [{ name: 'samples', dtype: 'f32', dims: [{ name: 'frame', size: 2 }, { name: 'channel', size: 2 }] }],
      default: {},
    }],
  });

  const received: SnapshotMsg[] = [];
  client.listen({ onSnapshot: (snap) => received.push(snap) });
  const sub = client.subscribe('speech_audio');
  peer.receive({
    type: 'snapshot',
    sub,
    view: 'speech_audio',
    seq: 7,
    stamp_ns: 42,
    kind: KIND_AUDIO,
    data_view: {},
    sample_rate: 16000,
    shape: [2, 2],
    data: new Float32Array([0.5, -0.5, 0.25, -0.25]),
    flags: 0,
    vmin: 0,
    vmax: 0,
    colormap: 0,
    stats: [-0.5, 0.5, 0.3952847],
    axes: [],
    empty: false,
  });

  assert.equal(received.length, 1);
  assert.equal(received[0].kind, KIND_AUDIO);
  assert.equal(received[0].sample_rate, 16000);
  assert.ok(received[0].data instanceof Float32Array);
  assert.deepEqual(Array.from(received[0].data), [0.5, -0.5, 0.25, -0.25]);
  assert.equal(client.audioSnapshots.get('speech_audio')?.seq, 7);

  // Switching to another session clears retained audio snapshots.
  peer.receive({ type: 'views', session: 'next-run', views: [] });
  assert.equal(client.audioSnapshots.size, 0);
});

test('Socket Retains Intervention Points Across Compact Controls and Resets on Session Change', (t) => {
  const { client, peer } = connected(t, {
    serverCaps: [...caps, CAP.interventions],
    sessionCaps: [...caps, CAP.interventions],
    controls: false,
  });
  const seen: Array<{ step?: number; points?: number; active?: number }> = [];
  client.listen({
    onControls: (c) => {
      if (!c) seen.push({});
      else seen.push({ step: c.run.step, points: c.interventions?.points?.length, active: c.interventions?.active.length });
    },
  });

  const pts = [
    { point: 'conv1', module: 'conv1', kind: 'module' },
    { point: 'fc1', module: 'fc1', kind: 'module' },
  ];
  peer.receive({
    type: 'controls',
    run: { state: 'running', step: 1 },
    params: [],
    actions: [],
    interventions: { points: pts, active: [] },
  });
  assert.equal(client.controls?.interventions?.points?.length, 2);

  // Compact CONTROLS without points keeps the 2 points and updates active/step.
  peer.receive({
    type: 'controls',
    run: { state: 'running', step: 2 },
    params: [],
    actions: [],
    interventions: { active: [{ point: 'conv1', op: 'ablate', state: 'active', since_step: 2 }] },
  });
  assert.deepEqual(client.controls?.interventions?.points, pts);
  assert.equal(client.controls?.interventions?.active.length, 1);
  assert.deepEqual(seen.at(-1), { step: 2, points: 2, active: 1 });

  // Explicit empty points replaces retained points.
  peer.receive({
    type: 'controls',
    run: { state: 'running', step: 3 },
    params: [],
    actions: [],
    interventions: { points: [], active: [] },
  });
  assert.deepEqual(client.controls?.interventions?.points, []);

  // Re-populate points, then switch session via VIEWS: stale points must not carry over.
  peer.receive({
    type: 'controls',
    run: { state: 'running', step: 4 },
    params: [],
    actions: [],
    interventions: { points: pts, active: [] },
  });
  assert.equal(client.controls?.interventions?.points?.length, 2);

  const current = () => client.controls;
  peer.receive({ type: 'views', session: 'next', views: [] });
  assert.equal(current(), null);
  peer.receive({
    type: 'controls',
    run: { state: 'running', step: 1 },
    params: [],
    actions: [],
    interventions: { active: [] },
  });
  assert.deepEqual(current()?.interventions?.points, []);
  assert.deepEqual(seen.at(-1), { step: 1, points: 0, active: 0 });
});
