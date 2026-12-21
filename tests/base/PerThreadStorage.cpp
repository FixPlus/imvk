#include "imvk/base/Utils.hpp"
#include <atomic>
#include <barrier>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace imvk {
TEST(PerThreadStorage, ForwardsNonDefaultAndMoveOnlyArguments) {
  PerThreadStorage<std::string> strings;
  EXPECT_EQ(strings.get(3, 'x'), "xxx");
  EXPECT_EQ(&strings.get(), &strings.get(5, 'y'));
  PerThreadStorage<std::unique_ptr<int>> pointers;
  EXPECT_EQ(*pointers.get(std::make_unique<int>(42)), 42);
}
TEST(PerThreadStorage,
     ConcurrentEntriesRemainDistinctAndThreadExitIsReclaimed) {
  struct Value {
    std::atomic<int> &alive;
    int number;
    Value(std::atomic<int> &count, int n) : alive(count), number(n) { ++alive; }
    ~Value() { --alive; }
  };
  std::atomic<int> alive = 0;
  PerThreadStorage<Value> registry;
  for (int round = 0; round < 4; ++round) {
    std::barrier rendezvous{16};
    std::vector<std::jthread> workers;
    for (int id = 0; id < 16; ++id)
      workers.emplace_back([&, id] {
        auto &value = registry.get(alive, id);
        rendezvous.arrive_and_wait();
        EXPECT_EQ(alive, 16);
        for (int iteration = 0; iteration < 100; ++iteration) {
          auto &again = registry.get(alive, -1);
          EXPECT_EQ(&again, &value);
          EXPECT_EQ(again.number, id);
        }
        rendezvous.arrive_and_wait();
      });
    workers.clear();
  }
  EXPECT_EQ(registry.get(alive, 99).number, 99);
  EXPECT_EQ(alive, 1);
}
} // namespace imvk
