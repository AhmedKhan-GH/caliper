// Key-space mask access. Header: hovered key, selected count, capacity, version.
// Each word after the header holds 32 selection bits.

fn pick__id(item: u32) -> vec2<u32> {
    return vec2<u32>(caliper_view.frame.z, item);
}

fn pick__hovered(key: u32) -> bool {
    return key != 0xffffffffu && caliper_key_mask[0] == key;
}

fn pick__selected(key: u32) -> bool {
    if (key >= caliper_key_mask[2]) {
        return false;
    }
    let word = 4u + (key >> 5u);
    if (word >= arrayLength(&caliper_key_mask)) {
        return false;
    }
    return (caliper_key_mask[word] & (1u << (key & 31u))) != 0u;
}

fn pick__selected_count() -> u32 {
    return caliper_key_mask[1];
}
