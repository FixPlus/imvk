#include "imvk/base/Utils.hpp"
#include <memory>
#include <string>

void imvkPublicTemplateProbe() {
  imvk::PerThreadStorage<std::string> strings;
  strings.get(3, 'x');
  imvk::PerThreadStorage<std::unique_ptr<int>> pointers;
  pointers.get(std::make_unique<int>(42));
  imvk::LinearTable<unsigned, std::unique_ptr<int>> table{8};
  table.emplace(std::make_unique<int>(1));
  imvk::Cache<std::string, std::unique_ptr<int>> cache{2};
  cache.get(std::string{"key"}, std::make_unique<int>(2));
}
