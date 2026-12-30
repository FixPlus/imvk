#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) uniform texture2D inputA;
layout(set = 0, binding = 1) uniform texture2D inputB;
layout(set = 0, binding = 2) uniform texture2D inputC;
#if BLOOM_DOWNSAMPLE
layout(rgba32f, set = 0, binding = 3) uniform writeonly image2D target;
#else
layout(rgba32f, set = 0, binding = 3) uniform image2D target;
#endif
layout(set = 0, binding = 4) uniform Parameters { vec4 value; } parameters;

// Explicit bilinear filtering keeps the sampled-image descriptor contract and
// works without requiring linear filtering support for the HDR image format.
vec3 bilinear(texture2D source, vec2 uv) {
  ivec2 size = textureSize(source, 0);
  vec2 p = uv * vec2(size) - .5;
  ivec2 base = ivec2(floor(p));
  vec2 f = fract(p);
  vec3 a = texelFetch(source, clamp(base, ivec2(0), size - 1), 0).rgb;
  vec3 b = texelFetch(source, clamp(base + ivec2(1, 0), ivec2(0), size - 1), 0).rgb;
  vec3 c = texelFetch(source, clamp(base + ivec2(0, 1), ivec2(0), size - 1), 0).rgb;
  vec3 d = texelFetch(source, clamp(base + ivec2(1, 1), ivec2(0), size - 1), 0).rgb;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = imageSize(target);
  if (any(greaterThanEqual(p, size)))
    return;
  vec2 uv = (vec2(p) + .5) / vec2(size);
  vec2 texel = 1. / vec2(textureSize(inputA, 0));
  vec3 color = vec3(0);
#if BLOOM_DOWNSAMPLE
  // Supercraft's overlapping bilinear boxes, expressed as 13 weighted taps.
  // The prefilter deliberately preserves all linear HDR radiance.
  for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x) {
      float weight = (x == 0 ? 2. : 1.) * (y == 0 ? 2. : 1.) / 32.;
      color += bilinear(inputA, uv + vec2(x, y) * 2. * texel) * weight;
    }
  for (int y = -1; y <= 1; y += 2)
    for (int x = -1; x <= 1; x += 2)
      color += bilinear(inputA, uv + vec2(x, y) * texel) * .125;
#else
  // Radius 3 in destination pixels in the reference is 1.5 source texels.
  for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x) {
      float weight = (x == 0 ? 2. : 1.) * (y == 0 ? 2. : 1.) / 16.;
      color += bilinear(inputA, uv + vec2(x, y) * 1.5 * texel) * weight;
    }
  if (parameters.value.x > 0.)
    // Each invocation reads and updates only its own destination pixel. The
    // filtered source is a different pyramid image, including at 1x1 sizes.
    color += imageLoad(target, p).rgb;
  else
    color *= .25; // Four accumulated levels have unit gain after resolving.
#endif
  // Retain the common signature used by interchangeable editor workloads.
  if (parameters.value.x < 0.)
    color += bilinear(inputB, uv) + bilinear(inputC, uv);
  imageStore(target, p, vec4(color, 1));
}
