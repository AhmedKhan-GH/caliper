// The seven word colors in word order, as sRGB bytes over 255.
const PALETTE = array<vec3<f32>, MAX_WORDS>(
    vec3<f32>(179.0, 139.0, 89.0) / 255.0,   // #b38b59
    vec3<f32>(228.0, 87.0, 46.0) / 255.0,    // #e4572e
    vec3<f32>(79.0, 174.0, 122.0) / 255.0,   // #4fae7a
    vec3<f32>(74.0, 110.0, 224.0) / 255.0,   // #4a6ee0
    vec3<f32>(43.0, 179.0, 177.0) / 255.0,   // #2bb3b1
    vec3<f32>(232.0, 224.0, 208.0) / 255.0,  // #e8e0d0
    vec3<f32>(166.0, 120.0, 224.0) / 255.0,  // #a678e0
);
const GROUND = vec3<f32>(18.0, 17.0, 15.0) / 255.0;  // #12110f

// Heat of word i at uv, read inside its own 64 by 64 block so it never bleeds.
fn heat_at(i: u32, uv: vec2<f32>) -> f32 {
    let side = f32(SIDE);
    let t = clamp(uv * side, vec2<f32>(0.5), vec2<f32>(side - 0.5));
    let size = vec2<f32>(side, f32(textureDimensions(heat).y));
    let at = vec2<f32>(t.x, f32(i * SIDE) + t.y) / size;
    return textureSampleLevel(heat, caliper_linear, at, 0.0).r;
}

@fragment
fn heat_blend(in: CaliperFullscreen) -> @location(0) vec4<f32> {
    // The image is a centered square of the panel, with the ground color around it.
    let panel = caliper_view.viewport.zw;
    let side = min(panel.x, panel.y);
    let uv = (in.uv * panel - (panel - side) * 0.5) / side;
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return vec4<f32>(GROUND, 1.0);
    }
    let rgb = textureSampleLevel(frame, caliper_linear, uv, 0.0).rgb;
    let words = min(textureDimensions(heat).y / SIDE, MAX_WORDS);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    var peak = 0.0;
    for (var i = 0u; i < words; i++) {
        let lit_word = params.selected < 0 || i32(i) == params.selected;
        let k = select(params.dimmed, 1.0, lit_word);
        let w = k * pow(heat_at(i, uv), params.sharpness);
        let v = pow(w, params.dominance);
        sum += PALETTE[i] * v;
        total += v;
        peak = max(peak, w);
    }
    let color = sum / max(total, 1e-20);
    let glow = clamp(peak * params.gain, 0.0, 1.0);
    let l = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let base = mix(rgb, vec3<f32>(l), params.desat) * (1.0 - params.veil);
    let lit = color * (0.45 + 0.9 * l);
    let out = base + (lit - base) * glow * params.cover;
    return vec4<f32>(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
