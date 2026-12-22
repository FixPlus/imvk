#include "imvk/base/Object.hpp"
#include "imvk/base/Utils.hpp"
#include <array>
#include <memory>
#include <string>

void imvkPublicTemplateProbe() {
  imvk::PerThreadStorage<std::string> strings;
  strings.get(3, 'x');
  imvk::PerThreadStorage<std::unique_ptr<int>> pointers;
  pointers.get(std::make_unique<int>(42));
  imvk::LinearTable<unsigned, std::unique_ptr<int>> table{8};
  table.emplace(std::make_unique<int>(1));
  std::array<imvk::FONodeRef, 0> dependencies{};
  imvk::FOUses fromRange{dependencies};
  imvk::FOUses fromCopy{fromRange};
  imvk::Cache<std::string, std::unique_ptr<int>> cache{2};
  cache.get(std::string{"key"}, std::make_unique<int>(2));
}
