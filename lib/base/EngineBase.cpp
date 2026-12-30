#include "imvk/base/EngineBase.hpp"
#include "imvk/base/Frame.hpp"

namespace imvk {

FramedEngine::FramedEngine(Context &ctx, const QueueCapsInfo &queueInfo,
                           unsigned frameInFlightCount)
    : EngineBase(ctx, queueInfo), m_gc(*this) {
  if (frameInFlightCount == 0)
    throw std::invalid_argument("frameInFlightCount must be positive");
  m_frames.reserve(frameInFlightCount);
  std::ranges::transform(std::ranges::iota_view{0u, frameInFlightCount},
                         std::back_inserter(m_frames), [this, &ctx](auto &&i) {
                           return FrameInfo{*this, i};
                         });
}
FramedEngine::~FramedEngine() { flush(); }

void FramedEngine::flush() {
  if (m_recording)
    throw std::logic_error("flush() during frame recording is not allowed");
  FrameInfo::waitAll(m_frames);
  FrameID lastRetired = 0;
  for (auto &&info : m_frames) {
    info.reset();
    if (info.frame().ordinal() > lastRetired)
      lastRetired = info.frame().ordinal();
  }
  assert(lastRetired == m_progress.lastRecorded());
  queue().acquire().get().waitIdle();
  m_gc.retireFrame(lastRetired);
  m_gc.waitIdle();
  while (!m_freeList.empty()) {
    m_gc.trySubmit(m_freeList);
    m_gc.waitIdle();
  }
}

void FramedEngine::waitTill(FrameID ordinal) {
  m_progress.validateWait(ordinal);
  FrameInfo::waitAllTill(m_frames, ordinal);
  publishRetirement();
}

FramedEngine::FrameInfo &FramedEngine::getNextFrame() {
  FrameInfo::waitAny(m_frames);
  boost::container::small_vector<std::reference_wrapper<FrameInfo>, 3> retired;
  std::ranges::copy_if(m_frames, std::back_inserter(retired),
                       [](auto &&info) { return info.isRetired(); });
  assert(!retired.empty());
  std::sort(retired.begin(), retired.end(), [](auto &&lhs, auto &&rhs) {
    return lhs.get().frame().ordinal() < rhs.get().frame().ordinal();
  });

  publishRetirement();
  auto &ret = retired.front().get();
  ret.record(m_progress.record());
  return ret;
}

void FramedEngine::publishRetirement() {
  auto oldRetired = m_retiredPrivate;
  m_retiredPrivate = m_progress.completedPrefix();
  if (oldRetired != m_retiredPrivate) {
    auto gcWaiting = m_gcWaitingFor.load(std::memory_order::relaxed);
    if (gcWaiting && gcWaiting <= m_retiredPrivate)
      m_gc.retireFrame(m_retiredPrivate);
  }
  if (!m_freeList.empty())
    m_gc.trySubmit(m_freeList);
}

FramedEngine::FrameInfo &FramedEngine::activeFrame(const Frame &frame) {
  if (!m_recording || &frame.engine() != this || frame.id() >= m_frames.size())
    throw std::logic_error("frame is not active on this engine");
  auto &info = m_frames[frame.id()];
  if (&frame != &info.frame() || info.status() != FrameInfo::stat::recd)
    throw std::logic_error("frame is not active on this engine");
  return info;
}
FramedEngine::FrameInfo &
FramedEngine::validateSubmission(const Frame &frame, SubmissionID submission) {
  auto &info = activeFrame(frame);
  if (submission.engine != this || submission.slot != frame.id() ||
      submission.ordinal != frame.ordinal() ||
      submission.index >= info.submissionCount())
    throw std::logic_error("submission does not belong to this active frame");
  return info;
}
void FramedEngine::claimExecution(const Frame &frame) {
  auto &info = activeFrame(frame);
  if (info.executionClaimed)
    throw std::logic_error("only one owning execution is allowed per frame");
  info.executionClaimed = true;
}
SubmissionID FramedEngine::submit(const Frame &frame, vkw::SubmitInfo info) {
  auto &active = activeFrame(frame);
  auto index = submit(std::move(info), active, true);
  return {this, frame.id(), frame.ordinal(), index};
}
bool FramedEngine::wait(const Frame &frame, SubmissionID submission,
                        uint64_t timeoutNs) {
  return validateSubmission(frame, submission)
      .wait(submission.index, timeoutNs);
}
bool FramedEngine::isComplete(const Frame &frame, SubmissionID submission) {
  return validateSubmission(frame, submission).isComplete(submission.index);
}
void FramedEngine::waitSubmitted(const Frame &frame) {
  auto &info = activeFrame(frame);
  if (info.submissionCount())
    info.wait(info.submissionCount() - 1, UINT64_MAX);
}

void FramedEngine::GarbageCollector::gcLoop(std::stop_token token) {
  FrameID lastRetired = 0;
  while (!token.stop_requested()) {
    if (m_currentList.empty()) {
      m_currentList.reset();
      std::unique_lock lc{m_listMutex};
      if (!m_pendingList.empty()) {
        std::swap(m_pendingList, m_currentList);
        continue;
      } else {
        m_idle = true;
        m_idleWaker.notify_one();
        m_waker.wait(lc, [this, &token]() {
          auto ret = !m_pendingList.empty() || token.stop_requested();
          if (!ret && !m_idle) {
            m_idleWaker.notify_one();
            m_idle = true;
          }
          return ret;
        });
        continue;
      }
    }
    while (!m_currentList.empty()) {
      auto nextFrame = m_currentList.nextElementTag();
      if (nextFrame > lastRetired) {
        std::unique_lock lc{m_listMutex};
        lastRetired = m_engine.m_retired.load(std::memory_order::acquire);
        if (lastRetired >= nextFrame)
          continue;
        m_engine.m_gcWaitingFor.store(nextFrame, std::memory_order::release);
        m_idle = true;
        m_idleWaker.notify_one();
        m_waker.wait(lc, [&]() {
          lastRetired = m_engine.m_retired.load(std::memory_order::acquire);
          auto ret = lastRetired >= nextFrame || token.stop_requested();
          if (!ret && !m_idle) {
            m_idleWaker.notify_one();
            m_idle = true;
          }
          return ret;
        });
        continue;
      }
      m_currentList.popNext();
    }
  }
  while (!m_currentList.empty())
    m_currentList.popNext();
  std::unique_lock lc{m_listMutex};
  while (!m_pendingList.empty())
    m_pendingList.popNext();
}

} // namespace imvk
