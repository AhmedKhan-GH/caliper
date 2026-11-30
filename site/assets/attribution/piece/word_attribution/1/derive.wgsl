// Heat: one invocation per word scales its 64 by 64 map to 0..255.
// Four r8unorm texels pack into one u32.
@compute @workgroup_size(MAX_WORDS)
fn write_heat(@builtin(global_invocation_id) id: vec3<u32>) {
    let s = shapes.maps;  // (1, words, 64, 64)
    let ok = s.z == SIDE && s.w == SIDE && s.y >= 1u && s.y <= MAX_WORDS;
    if (id.x == 0u) {
        heat_size = select(vec2<u32>(0u), vec2<u32>(SIDE, SIDE * s.y), ok);
    }
    if (!ok || id.x >= s.y) {
        return;
    }
    let first = id.x * SIDE * SIDE;
    var low = maps[first];
    var high = low;
    for (var p = 1u; p < SIDE * SIDE; p++) {
        low = min(low, maps[first + p]);
        high = max(high, maps[first + p]);
    }
    for (var q = 0u; q < SIDE * SIDE / 4u; q++) {
        var texels = 0u;
        for (var k = 0u; k < 4u; k++) {
            let x = (maps[first + 4u * q + k] - low) / (high - low + 1e-8);
            texels |= u32(round(clamp(x, 0.0, 1.0) * 255.0)) << (8u * k);
        }
        heat[first / 4u + q] = texels;
    }
}

// Frame: an (H, W, 4) u8 image already holds one packed RGBA word per texel.
@compute @workgroup_size(256)
fn write_frame(@builtin(global_invocation_id) id: vec3<u32>) {
    let s = shapes.image;  // (1, H, W, 4)
    let fits = s.y <= IMAGE_SIDE && s.z <= IMAGE_SIDE;
    let ok = s.w == 4u && s.y >= 1u && s.z >= 1u && fits;
    if (id.x == 0u) {
        frame_size = select(vec2<u32>(0u), vec2<u32>(s.z, s.y), ok);
    }
    if (!ok) {
        return;
    }
    for (var i = id.x; i < s.y * s.z; i += 65536u) {
        frame[i] = image[i];
    }
}
