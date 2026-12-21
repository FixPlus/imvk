#include "imvk/base/Utils.hpp"
#include <cstdint>
#include <gtest/gtest.h>
#include <string>
namespace imvk {
TEST(LinearTable, ClearReuseGrowthAndIntegralOverflowRespectReservedZero) {
  EXPECT_THROW((LinearTable<unsigned, int>{0}), std::invalid_argument);
  LinearTable<uint8_t, int> table{8};
  for (int i = 1; i <= 255; ++i)
    EXPECT_EQ(std::get<0>(table.emplace(i)), i);
  EXPECT_THROW(table.emplace(256), std::length_error);
  table.clear();
  EXPECT_FALSE(table.contains(0));
  EXPECT_EQ(std::get<0>(table.emplace(7)), 1);
  table.erase(1);
  EXPECT_EQ(std::get<0>(table.emplace(9)), 1);
}
struct MayThrow {
  int value;
  explicit MayThrow(int n) : value(n) {
    if (!n)
      throw std::runtime_error("constructor");
  }
};
TEST(LinearTable, FailedConstructionDoesNotConsumeNewOrReusableIndices) {
  LinearTable<int, MayThrow> table{1};
  EXPECT_THROW(table.emplace(0), std::runtime_error);
  EXPECT_EQ(std::get<0>(table.emplace(1)), 1);
  table.erase(1);
  EXPECT_THROW(table.emplace(0), std::runtime_error);
  EXPECT_EQ(std::get<0>(table.emplace(2)), 1);
  EXPECT_FALSE(table.contains(-1));
}
TEST(Cache, ZeroAndOneCapacityHaveDefinedLifetimes) {
  EXPECT_THROW((Cache<int, std::string>{0}), std::invalid_argument);
  Cache<int, std::string> cache{1};
  EXPECT_EQ(cache.get(1, "one"), "one");
  EXPECT_EQ(cache.get(2, "two"), "two");
  EXPECT_EQ(cache.size(), 1);
  EXPECT_EQ(cache.get(1, "new one"), "new one");
}
TEST(Cache, EvictionIsLeastRecentlyUsedAndConstructionFailurePreservesEntries) {
  Cache<int, MayThrow> cache{2};
  cache.get(1, 1);
  cache.get(2, 2);
  cache.get(1, 99);
  EXPECT_THROW(cache.get(3, 0), std::runtime_error);
  EXPECT_EQ(cache.size(), 2);
  EXPECT_EQ(cache.get(1, 99).value, 1);
  cache.get(3, 3);
  EXPECT_EQ(cache.get(2, 22).value, 22);
  EXPECT_EQ(cache.size(), 2);
}
} // namespace imvk
