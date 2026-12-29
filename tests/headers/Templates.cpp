#include "imvk/base/Object.hpp"
#include "imvk/base/Utils.hpp"
#include "imvk/graph/Runtime.hpp"
#include <array>
#include <memory>
#include <string>
#include <type_traits>

static_assert(std::is_abstract_v<imvk::graph::Runtime>);
static_assert(std::has_virtual_destructor_v<imvk::graph::Runtime>);

void imvkPublicTemplateProbe() {
  imvk::PerThreadStorage<std::string> strings;
  strings.get(3, 'x');
  imvk::PerThreadStorage<std::unique_ptr<int>> pointers;
  pointers.get(std::make_unique<int>(42));
  std::array<imvk::FONodeRef, 0> dependencies{};
  imvk::FOUses fromRange{dependencies};
  imvk::FOUses fromCopy{fromRange};
  imvk::Cache<std::string, std::unique_ptr<int>> cache{2};
  cache.get(std::string{"key"}, std::make_unique<int>(2));
}
