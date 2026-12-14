struct KeyMaskOp {
    pointer: vec2<i32>,
    pick_id: u32,
    operation: u32,
    version: u32,
    capacity: u32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(0) var<uniform> op: KeyMaskOp;
@group(0) @binding(1) var<storage, read_write> mask: array<atomic<u32>>;
@group(0) @binding(2) var ids: texture_2d<u32>;
@group(0) @binding(3) var<storage, read> keys: array<u32>;

// Operation 0 clears a region selection. Operation 1 clears hover.
// Operation 2 resolves hover. Operation 3 replaces selection on an ID hit.
// Operation 4 copies a saved mask through the read-only buffer binding.
// Operation 5 restores saved selection count and bits while keeping current hover and capacity.
@compute @workgroup_size(64)
fn key_mask_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (op.operation == 4u) {
        if (i < 4u + (op.capacity + 31u) / 32u) { atomicStore(&mask[i], keys[i]); }
        return;
    }
    if (op.operation == 5u) {
        if (i == 0u) {
            atomicStore(&mask[1], keys[1]);
            atomicStore(&mask[2], op.capacity);
            atomicStore(&mask[3], op.version);
        }
        if (i >= 4u && i < 4u + (op.capacity + 31u) / 32u) { atomicStore(&mask[i], keys[i]); }
        return;
    }
    if (op.operation == 0u) {
        if (i < (op.capacity + 31u) / 32u) { atomicStore(&mask[4u + i], 0u); }
        if (i == 0u) {
            atomicStore(&mask[1], 0u);
            atomicStore(&mask[3], op.version);
        }
        return;
    }
    if (op.operation == 1u) {
        if (i == 0u) {
            atomicStore(&mask[0], 0xffffffffu);
            atomicStore(&mask[3], op.version);
        }
        return;
    }
    let size = vec2<i32>(textureDimensions(ids));
    if (any(op.pointer < vec2<i32>(0)) || any(op.pointer >= size)) { return; }
    let hit = textureLoad(ids, op.pointer, 0).xy;
    if (hit.x != op.pick_id) { return; }
    var key = hit.y;
    if (hit.y < keys[0]) { key = keys[1u + hit.y * 2u]; }
    if (key >= op.capacity) { return; }
    if (op.operation == 3u) {
        let word = key >> 5u;
        if (i < (op.capacity + 31u) / 32u) {
            atomicStore(&mask[4u + i], select(0u, 1u << (key & 31u), i == word));
        }
        if (i == 0u) { atomicStore(&mask[1], 1u); }
    }
    if (i == 0u) {
        atomicStore(&mask[0], key);
        atomicStore(&mask[3], op.version);
    }
}
