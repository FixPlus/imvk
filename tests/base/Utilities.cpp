#include "../Test.hpp"

#include "imvk/base/Utils.hpp"
#include <string>
namespace imvk {
struct MayThrow {
  int value;
  explicit MayThrow(int n) : value(n) {
    if (!n)
      throw std::runtime_error("constructor");
  }
};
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
namespace {
struct InsertionHash {
  inline static bool fail = false;
  size_t operator()(int key) const {
    if (fail)
      throw std::runtime_error("table insertion hash");
    return std::hash<int>{}(key);
  }
};
struct InsertionPayload {
  inline static int alive = 0;
  int value;
  InsertionPayload(int value, bool failInsertion) : value(value) {
    ++alive;
    InsertionHash::fail = failInsertion;
  }
  InsertionPayload(InsertionPayload &&other) noexcept : value(other.value) {
    ++alive;
  }
  InsertionPayload &operator=(InsertionPayload &&) = default;
  ~InsertionPayload() { --alive; }
};
} // namespace
TEST(Cache, FailedTableInsertionReclaimsPayloadAndPreservesExistingEntries) {
  {
    Cache<int, InsertionPayload, CachePolicy::LRU, InsertionHash> cache{2};
    cache.get(1, 11, false);
    EXPECT_THROW(cache.get(2, 22, true), std::runtime_error);
    InsertionHash::fail = false;
    EXPECT_EQ(InsertionPayload::alive, 1);
    EXPECT_EQ(cache.size(), 1);
    EXPECT_EQ(cache.get(1, 99, false).value, 11);
    EXPECT_EQ(cache.get(2, 22, false).value, 22);
    EXPECT_EQ(cache.size(), 2);
  }
  EXPECT_EQ(InsertionPayload::alive, 0);
}
} // namespace imvk
