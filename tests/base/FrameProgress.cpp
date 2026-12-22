#include "../Test.hpp"

#include "imvk/base/detail/FrameProgress.hpp"

namespace imvk::detail {
TEST(FrameProgress, LatestSubmittedCompletedAndFlushedOrdinals) {
  FrameProgress progress;
  EXPECT_NO_THROW(progress.validateWait(0));
  EXPECT_THROW(progress.validateWait(1), std::runtime_error);
  auto frame = progress.record();
  EXPECT_THROW(progress.validateWait(frame), std::runtime_error);
  progress.submit(frame);
  EXPECT_NO_THROW(progress.validateWait(frame));
  progress.complete(frame);
  EXPECT_EQ(progress.completedPrefix(), frame);
  EXPECT_NO_THROW(progress.validateWait(frame));
}
TEST(FrameProgress, OutOfOrderCompletionAndCancellationPreservePrefix) {
  FrameProgress progress;
  auto first = progress.record(), second = progress.record(),
       third = progress.record();
  progress.submit(first);
  progress.submit(third);
  progress.complete(third);
  EXPECT_EQ(progress.completedPrefix(), 0);
  EXPECT_NO_THROW(progress.validateWait(first));
  EXPECT_THROW(progress.validateWait(third), std::runtime_error);
  progress.cancel(second);
  EXPECT_NO_THROW(progress.validateWait(third));
  progress.complete(first);
  EXPECT_EQ(progress.completedPrefix(), third);
  EXPECT_NO_THROW(progress.validateWait(third));
}
TEST(FrameProgress, OutOfOrderCompletionBeyondInlineCapacityPreservesPrefix) {
  FrameProgress progress;
  for (FrameID id = 1; id <= 64; ++id) {
    EXPECT_EQ(progress.record(), id);
    progress.submit(id);
  }
  for (FrameID id = 64; id > 1; --id) {
    progress.complete(id);
    EXPECT_EQ(progress.completedPrefix(), 0);
  }
  EXPECT_NO_THROW(progress.validateWait(64));
  progress.complete(1);
  EXPECT_EQ(progress.completedPrefix(), 64);
}
} // namespace imvk::detail
