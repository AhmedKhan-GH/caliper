// Inserted into caliper-views-loader.js before feedUiPiece when web/wasm is configured with
// CALIPER_WEB_WASM_MODULES=ON (CMakeLists.txt), so a build without compiled modules ships the loader
// unchanged. Indentation matches the handle object in the loader.
    // The bytes of a compiled module (a Uint8Array) under its SHA-256 hex, before the piece that
    // names it in "modules" (docs/development/ui-pieces.md, Compiled Modules).
    feedUiModule(hash, bytes) {
      if (destroyed || (feed !== 'ui' && kind !== 'ui')) return false;
      const name = module.stringToNewUTF8(String(hash));
      const at = bytes.length ? module._malloc(bytes.length) : 0;
      if (bytes.length && !at) {
        module._free(name);
        return false;
      }
      try {
        if (bytes.length) module.HEAPU8.set(bytes, at);
        return module._caliper_views_feed_ui_module(name, at, bytes.length) === 1;
      } finally {
        if (at) module._free(at);
        module._free(name);
      }
    },
