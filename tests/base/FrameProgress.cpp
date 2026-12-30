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

namespace imvk::detail {
TEST(FrameProgress, OpenOrdinalBlocksRetirementUntilExplicitClosure) {
  FrameProgress progress;
  auto active = progress.record();
  // Accepting and awaiting batches does not close the ordinal.
  EXPECT_THROW(progress.validateWait(active), std::runtime_error);
  auto later = progress.record();
  progress.close(later, false, true);
  EXPECT_EQ(progress.completedPrefix(), 0u);
  EXPECT_THROW(progress.validateWait(later), std::runtime_error);
  progress.close(active, true, true);
  EXPECT_NO_THROW(progress.validateWait(later));
  EXPECT_EQ(progress.completedPrefix(), 0u);
  progress.complete(active);
  EXPECT_EQ(progress.completedPrefix(), later);
  auto empty = progress.record();
  progress.close(empty, false, false);
  EXPECT_EQ(progress.completedPrefix(), empty);
}
} // namespace imvk::detail
