#include "../Test.hpp"

#include "imvk/base/detail/Completion.hpp"
#include <cstdlib>
#include <exception>
#include <future>
#include <memory>
#include <stdexcept>

namespace {
struct Resource {
  bool &finished;
  int &destroyed;
  ~Resource() {
    EXPECT_TRUE(finished);
    ++destroyed;
  }
};
struct Submission {
  std::unique_ptr<Resource> resource;
  int &waits;
  Submission(bool &finished, int &destroyed, int &count)
      : resource(new Resource{finished, destroyed}), waits(count) {}
  void wait() {
    ++waits;
    resource->finished = true;
  }
};
using Completion = imvk::detail::Completion<Submission>;
std::future<void> submit(bool &finished, int &destroyed, int &waits) {
  auto completion = std::make_unique<Completion>(finished, destroyed, waits);
  auto *owner = completion.get();
  auto future =
      std::async(std::launch::deferred,
                 [completion = std::move(completion)] { completion->wait(); });
  owner->arm();
  return future;
}
TEST(Completion, DroppedFutureRetiresBeforeDestroyingResources) {
  bool finished = false;
  int destroyed = 0, waits = 0;
  {
    auto future = submit(finished, destroyed, waits);
    EXPECT_EQ(destroyed, 0);
  }
  EXPECT_EQ(waits, 1);
  EXPECT_EQ(destroyed, 1);
}
TEST(Completion, OverwrittenFutureAndExceptionUnwindingRetireResources) {
  bool first = false, second = false;
  int destroyed = 0, waits = 0;
  try {
    auto future = submit(first, destroyed, waits);
    future = submit(second, destroyed, waits);
    EXPECT_TRUE(first);
    EXPECT_EQ(destroyed, 1);
    throw std::runtime_error("unwind");
  } catch (const std::runtime_error &) {
  }
  EXPECT_TRUE(second);
  EXPECT_EQ(waits, 2);
  EXPECT_EQ(destroyed, 2);
}
TEST(Completion, ExplicitWaitRetiresOnlyOnceAndNeedsNoEngine) {
  bool finished = false;
  int destroyed = 0, waits = 0;
  auto future = submit(finished, destroyed, waits);
  future.get();
  EXPECT_TRUE(finished);
  EXPECT_EQ(waits, 1);
  EXPECT_EQ(destroyed, 1);
}
#if GTEST_HAS_DEATH_TEST
TEST(Completion, FailedCleanupTerminatesBeforeReleasingPendingPayload) {
  EXPECT_EXIT(
      {
        std::set_terminate([] { std::_Exit(42); });
        struct FailedWait {
          void wait() { throw std::runtime_error("device wait failure"); }
          ~FailedWait() { std::_Exit(43); }
        };
        imvk::detail::Completion<FailedWait> completion;
        completion.arm();
      },
      ::testing::ExitedWithCode(42), "");
}
#endif
} // namespace
