// The second dispatch of a region selection on Vulkan (src/host/draw/draw_runtime.cpp).
// The composed pass reads the piece's inputs with checked access and writes one key
// per item, or 0xffffffff for an item outside the region. Naga 30 cannot emit a checked
// indexed atomic in SPIR-V, thus this built-in pass sets the selection bits. It checks
// each index itself and uses the grid of the composed pass.
@group(0) @binding(6) var<storage, read_write> mask: array<atomic<u32>>;
@group(3) @binding(3) var<storage, read> region_keys: array<u32>;

@compute @workgroup_size(64)
fn caliper_region_mask(@builtin(global_invocation_id) gid: vec3<u32>,
                       @builtin(num_workgroups) groups: vec3<u32>) {
    let item = gid.x + gid.y * groups.x * 64u;
    if (item >= arrayLength(&region_keys) || arrayLength(&mask) < 4u) { return; }
    let key = region_keys[item];
    if (key >= atomicLoad(&mask[2])) { return; }
    let word = 4u + (key >> 5u);
    if (word >= arrayLength(&mask)) { return; }
    let bit = 1u << (key & 31u);
    let previous = atomicOr(&mask[word], bit);
    if ((previous & bit) == 0u) { atomicAdd(&mask[1], 1u); }
}
