#pragma once
#include "imvk/base/Context.hpp"

namespace imvk {
struct ComputeEngineCreateInfo {};

/// Reserved, unavailable standalone engine API. There is no dedicated compute
/// component or dispatch implementation. Use graph::ComputePass through the
/// graphics-backed materialization environment for supported compute workflows.
class ComputeEngine {
public:
  static constexpr bool available = false;
  ComputeEngine(Context &, const ComputeEngineCreateInfo &) = delete;
};
} // namespace imvk
