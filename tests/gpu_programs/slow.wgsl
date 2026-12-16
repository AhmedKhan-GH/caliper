// Sum each block of weights into one pixel.
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@compute @workgroup_size(8, 8) fn blocks(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= 16u || id.y >= 16u) { return; }
  var acc = 0.0;
  let pixel = id.y * 16u + id.x;
  for (var k = 0u; k < 16u; k++) { acc += w[pixel * 16u + k]; }
  pixels[pixel] = pack4x8unorm(vec4<f32>(fract(acc), 0.0, 0.0, 1.0));
}
