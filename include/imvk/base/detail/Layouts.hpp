#pragma once
#include <algorithm>
#include <ranges>
#include <stdexcept>

namespace imvk::detail {
inline bool immutableSamplersEqual(const auto &a, const auto &b) {
  if (!a.pImmutableSamplers || !b.pImmutableSamplers)
    return a.pImmutableSamplers == b.pImmutableSamplers;
  return std::equal(a.pImmutableSamplers,
                    a.pImmutableSamplers + a.descriptorCount,
                    b.pImmutableSamplers);
}
inline bool sameBinding(const auto &a, const auto &b) {
  return a.binding == b.binding && a.descriptorType == b.descriptorType &&
         a.descriptorCount == b.descriptorCount &&
         a.stageFlags == b.stageFlags && immutableSamplersEqual(a, b);
}
inline void mergeBinding(auto &bindings, const auto &binding) {
  auto found = std::ranges::find_if(bindings, [&](const auto &other) {
    return other.binding == binding.binding;
  });
  if (found == bindings.end()) {
    bindings.push_back(binding);
    return;
  }
  if (found->descriptorType != binding.descriptorType ||
      found->descriptorCount != binding.descriptorCount ||
      !immutableSamplersEqual(*found, binding))
    throw std::invalid_argument("conflicting reflected descriptor binding");
  found->stageFlags |= binding.stageFlags;
}
} // namespace imvk::detail
