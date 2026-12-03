// One invocation per mark. Selection ignores the depth image.
fn caliper_inside(p: vec2<f32>) -> bool {
    if (caliper_pick.region.x == 1u) {
        return all(p >= caliper_pick.bounds.xy) && all(p <= caliper_pick.bounds.zw);
    }
    let n = caliper_pick.region.y;
    if (n < 3u) { return false; }
    var inside = false;
    var a = caliper_pick_polygon[n - 1u];
    for (var i = 0u; i < n; i++) {
        let b = caliper_pick_polygon[i];
        if ((a.y > p.y) != (b.y > p.y)) {
            if (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) { inside = !inside; }
        }
        a = b;
    }
    return inside;
}

@compute @workgroup_size(64)
fn caliper_pick_region(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x + gid.y * caliper_pick.region.w;
    if (item >= caliper_pick.region.z) { return; }
    let key = pick__key(item);
    if (key >= atomicLoad(&caliper_key_mask[2])) { return; }
    let p = caliper_item_position_impl(item);
    // Bit tests reject both infinities and NaNs without fast-math assumptions.
    if (p.w <= 0.0 || any((bitcast<vec4<u32>>(p) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u))) { return; }
    let c = caliper_view.clip_from_world * vec4<f32>(p.xyz, 1.0);
    if (c.w <= 0.0 || c.z < 0.0 || any((bitcast<vec4<u32>>(c) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u))) { return; }
    let pixel = vec2<f32>(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5) * caliper_view.viewport.zw;
    if (!caliper_inside(pixel)) { return; }
    let bit = 1u << (key & 31u);
    let previous = atomicOr(&caliper_key_mask[4u + (key >> 5u)], bit);
    if ((previous & bit) == 0u) { atomicAdd(&caliper_key_mask[1], 1u); }
}
