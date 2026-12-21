#version 450
vec4 imvk_probe() {
  ivec2 integral = ivec2(1, 2);
  vec3 value = vec3(integral, 0);
  return vec4(value, 1.0);
}
