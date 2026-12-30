#pragma once
#include <algorithm>
#include <cmath>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/glm.hpp>
#include <limits>

namespace imvk::utils {
struct ShadowCamera {
  glm::mat4 viewProjection;
  glm::vec3 position;
  float worldTexelSize;
};

// Fit static world-space bounds, independently of the viewer, so camera motion
// cannot move the shadow projection. The padding also covers PCF/normal
// offsets.
inline ShadowCamera directionalShadowCamera(glm::vec3 minimum,
                                            glm::vec3 maximum,
                                            glm::vec3 direction,
                                            unsigned resolution = 2048) {
  direction = glm::dot(direction, direction) > .0001f
                  ? glm::normalize(direction)
                  : glm::vec3(0, -1, 0);
  auto center = (minimum + maximum) * .5f;
  auto radius = std::max(glm::length(maximum - minimum) * .5f, .5f);
  auto padding = std::max(radius * .05f, .1f);
  auto position = center - direction * (radius + padding * 2.f);
  auto up =
      std::abs(direction.y) > .95f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
  auto view = glm::lookAtRH(position, center, up);
  glm::vec3 low(std::numeric_limits<float>::max()), high(-low);
  for (unsigned i = 0; i < 8; ++i) {
    auto corner =
        glm::vec3(i & 1 ? maximum.x : minimum.x, i & 2 ? maximum.y : minimum.y,
                  i & 4 ? maximum.z : minimum.z);
    auto p = glm::vec3(view * glm::vec4(corner, 1));
    low = glm::min(low, p);
    high = glm::max(high, p);
  }
  auto nearPlane = std::max(.01f, -high.z - padding);
  auto farPlane = std::max(nearPlane + .01f, -low.z + padding);
  auto projection =
      glm::orthoRH_ZO(low.x - padding, high.x + padding, low.y - padding,
                      high.y + padding, nearPlane, farPlane);
  projection[1][1] *= -1.f;
  projection[3][1] *= -1.f;
  return {projection * view, position,
          (std::max(high.x - low.x, high.y - low.y) + 2.f * padding) /
              float(std::max(resolution, 1u))};
}
} // namespace imvk::utils
