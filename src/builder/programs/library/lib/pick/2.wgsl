// Key-space mask access. Header: hovered key, selected count, capacity, version.
// Each word after the header holds 32 selection bits.

fn pick__id(item: u32) -> vec2<u32> {
    return vec2<u32>(caliper_view.frame.z, pick__key(item));
}

fn pick__word(i: u32) -> u32 { return caliper_key_mask[i]; }

fn pick__key(item: u32) -> u32 {
    if (item < caliper_pick_keys[0]) { return caliper_pick_keys[1u + item]; }
    return item;
}

fn pick__hovered(key: u32) -> bool {
    return key != 0xffffffffu && pick__word(0u) == key;
}

fn pick__selected(key: u32) -> bool {
    if (key >= pick__word(2u)) {
        return false;
    }
    let word = 4u + (key >> 5u);
    if (word >= arrayLength(&caliper_key_mask)) {
        return false;
    }
    return (pick__word(word) & (1u << (key & 31u))) != 0u;
}

fn pick__selected_count() -> u32 {
    return pick__word(1u);
}

fn pick__color(color: vec4<f32>, key: u32) -> vec4<f32> {
    if (caliper_pick.hover.a > 0.0 && pick__hovered(key)) { return vec4<f32>(caliper_pick.hover.rgb, color.a); }
    if (caliper_pick.selection.a > 0.0 && pick__selected(key)) { return vec4<f32>(caliper_pick.selection.rgb, color.a); }
    return color;
}
