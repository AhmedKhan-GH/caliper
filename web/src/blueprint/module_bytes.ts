/**
 * Integrity of a compiled module that the page fetched (docs/development/ui-pieces.md, Compiled
 * Modules): the descriptor names each module by the SHA-256 of its bytes, and the page instantiates
 * only bytes whose digest equals that name. Without SubtleCrypto, as on a page outside a secure
 * context, nothing can be verified, so nothing is accepted.
 */
export async function moduleBytesMatch(bytes: Uint8Array<ArrayBuffer>, sha256Hex: string): Promise<boolean> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle || !/^[0-9a-f]{64}$/.test(sha256Hex)) return false;
  const digest = new Uint8Array(await subtle.digest('SHA-256', bytes));
  let hex = '';
  for (const b of digest) hex += b.toString(16).padStart(2, '0');
  return hex === sha256Hex;
}
