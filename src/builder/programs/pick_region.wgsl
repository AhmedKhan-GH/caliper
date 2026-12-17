// One invocation per mark. Selection ignores the depth image. compose_draw.cpp adds the entry point.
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

// The key of an item whose position lies in the region, or 0xffffffff.
fn caliper_region_key(item: u32) -> u32 {
    let key = pick__key(item);
    if (key >= pick__word(2u)) { return 0xffffffffu; }
    let p = caliper_item_position_impl(item);
    // Bit tests reject both infinities and NaNs without fast-math assumptions.
    if (p.w <= 0.0 || any((bitcast<vec4<u32>>(p) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u))) { return 0xffffffffu; }
    let c = caliper_view.clip_from_world * vec4<f32>(p.xyz, 1.0);
    if (c.w <= 0.0 || c.z < 0.0 || any((bitcast<vec4<u32>>(c) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u))) { return 0xffffffffu; }
    let pixel = vec2<f32>(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5) * caliper_view.viewport.zw;
    if (!caliper_inside(pixel)) { return 0xffffffffu; }
    return key;
}
