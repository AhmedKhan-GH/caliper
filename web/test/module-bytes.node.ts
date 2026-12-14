import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';

import { moduleBytesMatch } from '../src/blueprint/module_bytes.js';

const bytes = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
const hash = createHash('sha256').update(bytes).digest('hex');

test('module bytes match the SHA-256 that the descriptor names', async () => {
  assert.equal(await moduleBytesMatch(bytes, hash), true);
});

test('a changed byte, another hash or a malformed hash is refused', async () => {
  const changed = bytes.slice();
  changed[7] = 1;
  assert.equal(await moduleBytesMatch(changed, hash), false);
  assert.equal(await moduleBytesMatch(bytes, '0'.repeat(64)), false);
  assert.equal(await moduleBytesMatch(bytes, hash.toUpperCase()), false);
  assert.equal(await moduleBytesMatch(bytes, hash.slice(1)), false);
});
