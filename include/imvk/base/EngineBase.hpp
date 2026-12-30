#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <iterator>
#include <stop_token>
#include <thread>
#include <type_traits>

#include <concepts>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

#include "imvk/base/Context.hpp"
#include "imvk/base/Frame.hpp"
#include "imvk/base/detail/Completion.hpp"
#include "imvk/base/detail/FrameProgress.hpp"

#include <boost/scope/scope_exit.hpp>

#include "vkw/CommandPool.hpp"
#include "vkw/CommandRecorder.hpp"
#include "vkw/DescriptorSet.hpp"
#include "vkw/Fence.hpp"

#include <future>
#include <queue>
#include <typeindex>
#include <unordered_map>

namespace imvk {

/// @brief Engine base is common base class for any engine. It allocates
/// a queue and command pool for this queue to be used for submitting
/// work recorded by engine. Engine implementation is expected to not
/// use any other queues.
class EngineBase {
private:
  class QueueReservation {
  public:
    QueueReservation(Context &context, const QueueCapsInfo &info)
        : m_context(context), m_queue(context.allocateQueue(info)) {}
    QueueReservation(const QueueReservation &) = delete;
    QueueReservation &operator=(const QueueReservation &) = delete;
    Queue &get() const { return m_queue; }
    ~QueueReservation() { m_context.freeQueue(m_queue); }

  private:
    Context &m_context;
    Queue &m_queue;
  };
  template <typename Retained> struct OneTimeSubmit {
    template <typename Resource>
    OneTimeSubmit(EngineBase &engine, Resource &&keepAlive)
        : pool{engine.m_context.get().device(),
               VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
               engine.m_queue.get().acquire().get().family().index()},
          buffer{pool}, fence{engine.m_context.get().device()},
          retained(std::forward<Resource>(keepAlive)) {}
    void wait() { fence.wait(); }
    vkw::CommandPool pool;
    vkw::PrimaryCommandBuffer buffer;
    vkw::Fence fence;
    Retained retained;
  };

public:
  /// @brief  EngineBase constructor
  /// @param ctx reference to context this engine will be operating within.
  /// @param queueInfo create info for engine queue.
  EngineBase(Context &ctx, const QueueCapsInfo &queueInfo)
      : m_context(ctx), m_queue(ctx, queueInfo),
        m_commandPool(ctx.device(),
                      VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                      m_queue.get().acquire().get().family().index()),
        m_dummy(ctx.device()) {};

  Context &context() const { return m_context; }
  auto &commandPool() { return m_commandPool; }
  const auto &commandPool() const { return m_commandPool; }

  /// Context/device must outlive the returned future. Dropping or overwriting
  /// a pending future blocks until completion. Each submission owns its pool,
  /// so the engine may be destroyed first. Calls on one engine are serialized
  /// by the caller. keepAlive retains any workload resources through
  /// completion.
  template <typename Retained = std::nullptr_t>
  std::future<void> oneTimeSubmit(auto &&recorder,
                                  Retained &&keepAlive = nullptr) {
    using Submission = OneTimeSubmit<std::decay_t<Retained>>;
    auto completion = std::make_unique<detail::Completion<Submission>>(
        *this, std::forward<Retained>(keepAlive));
    auto *owner = completion.get();
    auto result =
        std::async(std::launch::deferred, [completion = std::move(completion)] {
          completion->wait();
        });
    auto &submission = owner->value();
    {
      vkw::BufferRecorder rcd{submission.buffer,
                              VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
      std::invoke(recorder, rcd);
    }
    vkw::SubmitInfo submitInfo;
    submitInfo.addCommands(submission.buffer);
    m_queue.get().acquire().get().submit(submitInfo, submission.fence);
    owner->arm();
    return result;
  }
  const vkw::DescriptorSetLayout &dummyDescriptorSetLayout() const {
    return m_dummy;
  }

  virtual ~EngineBase() = default;

protected:
  /// @brief Only engine implementation is expected to have access to the queue.
  /// @return queue
  Queue &queue() const { return m_queue.get(); }

private:
  std::reference_wrapper<Context> m_context;
  QueueReservation m_queue;
  vkw::CommandPool m_commandPool;
  vkw::DescriptorSetLayout m_dummy;
};

/// @brief Implements a common interface for frame-based engines.
/// It allows to allocate resources on a per-frame basis and manage
/// switching of frames.
class FramedEngine : public EngineBase {
public:
  /// @brief  FramedEngine constructor
  /// @param ctx context passed to EngineBase
  /// @param queueInfo queueInfo passed to EngineBase
  /// @param frameInFlightCount count of expected frames in flight for this
  /// engine.
  FramedEngine(Context &ctx, const QueueCapsInfo &queueInfo,
               unsigned frameInFlightCount);

  auto getFIFCount() const { return m_frames.size(); }

  auto frameIds() const { return std::ranges::iota_view{0ul, getFIFCount()}; }

  auto totalNodeCount() const { return m_nodeCounter; }
  /// @brief Creates new object node of specified type T. Operations with nodes
  /// are not internally synchronized, therefore this function is not
  /// thread-safe.
  /// @tparam T is a type of node to create. Must be derived from FONodeBase.
  /// @param args to pass to T's constructor.
  /// @return a shared reference to instance of T.
  template <std::derived_from<FONodeBase> T, typename... Args>
  Ref<T> createNode(Args &&...args) {
    ++m_nodeCounter;
    return new T(*this, std::forward<Args>(args)...);
  }

  /// Record a frame. The optional returned submission is its final batch.
  /// Earlier frame.submit() batches survive an empty return or an exception.
  void submitFrame(auto &&frameRecord) {
    if (m_recording)
      throw std::logic_error("recursive frame recording is not allowed");
    auto &nextFrame = getNextFrame();
    m_recording = true;
    boost::scope::scope_exit closeRecording{[&]() noexcept {
      nextFrame.close();
      m_recording = false;
    }};
    auto submitOpt = std::invoke(
        std::forward<decltype(frameRecord)>(frameRecord), nextFrame.frame());
    if (submitOpt)
      submit(*std::move(submitOpt), nextFrame, false);
    nextFrame.close();
    publishRetirement();
    if (nextFrame.submissionCount())
      postSubmit(nextFrame.frame());
  }

  bool isRecording() const noexcept { return m_recording; }
  // Reserve the one owning executor allowed in a frame recording scope.
  void claimExecution(const Frame &frame);
  SubmissionID submit(const Frame &frame, vkw::SubmitInfo info);
  bool wait(const Frame &frame, SubmissionID submission, uint64_t timeoutNs);
  bool isComplete(const Frame &frame, SubmissionID submission);
  void waitSubmitted(const Frame &frame);

  /// Wait for closed frames and collect resources. Rejects active recording.
  void flush();

  /// @brief waits for all submitted frames with ordinal less or equal of given
  /// to retire. This call will fail if any frame with ordinal less or equal of
  /// given is still recording. Cancelled recordings are terminal (no GPU work).
  /// @param ordinal to wait for.
  void waitTill(FrameID ordinal);

  ~FramedEngine() override;

protected:
  virtual void postSubmit(const Frame &frame) = 0;

private:
  class FreeQueueBase {
  public:
    virtual bool empty() = 0;
    virtual FrameID nextElementTag() = 0;
    virtual void popNext() = 0;
    virtual void reset() = 0;
    virtual ~FreeQueueBase() = default;
  };

  template <typename T> class FreeQueue : public FreeQueueBase {
  public:
    bool empty() override { return m_current == m_list.size(); }
    FrameID nextElementTag() override { return m_list[m_current]->second; }
    void popNext() override { m_list[m_current++].reset(); }
    void reset() override {
      m_current = 0;
      m_list.clear();
    }
    void destroy(FObject<T> &&obj) { m_list.emplace_back(std::move(obj)); }

  private:
    ptrdiff_t m_current = 0;
    std::vector<std::optional<FObject<T>>> m_list;
  };

  class FreeList {
  public:
    template <typename T> void destroy(FObject<T> &&obj) {
      auto &freeQueue = m_queues.try_emplace(typeid(T), nullptr).first->second;
      if (!freeQueue)
        freeQueue = std::make_unique<FreeQueue<T>>();
      m_list.push_back(typeid(T));
      static_cast<FreeQueue<T> &>(*freeQueue).destroy(std::move(obj));
    }
    bool empty() { return m_current == m_list.size(); }
    FrameID nextElementTag() {
      return m_queues[m_list[m_current]]->nextElementTag();
    }
    void popNext() { m_queues[m_list[m_current++]]->popNext(); }
    void reset() {
      m_current = 0;
      m_list.clear();
      for (auto &&q : m_queues | std::views::elements<1>) {
        q->reset();
      }
    }

  private:
    ptrdiff_t m_current = 0;
    std::vector<std::type_index> m_list;
    std::unordered_map<std::type_index, std::unique_ptr<FreeQueueBase>>
        m_queues;
  };

public:
  /// @brief enqueues object in free list. Objects are freed strictly in order
  /// they were enqueued and only after last frame they were used in is retired.
  /// @param object pointer to FObject instance to destroy.
  template <typename T> void destroyObject(FObject<T> &&object) {
    m_freeList.destroy<T>(std::move(object));
  }

private:
  class GarbageCollector final {
  public:
    GarbageCollector(FramedEngine &engine)
        : m_engine(engine), m_thread(gcLoopProxy, std::ref(*this)) {}

    void retireFrame(FrameID frame) {
      std::unique_lock lc{m_listMutex};
      m_engine.m_retired.store(frame, std::memory_order::relaxed);
      m_engine.m_gcWaitingFor.store(0, std::memory_order::release);
      m_idle = false;
      lc.unlock();
      m_waker.notify_one();
    }

    void trySubmit(FreeList &nextList) {
      std::unique_lock lc{m_listMutex};
      if (!m_pendingList.empty())
        return;
      m_idle = false;
      std::swap(nextList, m_pendingList);
      lc.unlock();
      m_waker.notify_one();
    }

    void waitIdle() {
      std::unique_lock lc{m_listMutex};
      if (m_idle)
        return;
      m_idleWaker.wait(lc, [this]() { return m_idle; });
    }
    ~GarbageCollector() {
      std::unique_lock lc{m_listMutex};
      m_thread.request_stop();
      lc.unlock();
      m_waker.notify_one();
    }

  private:
    static void gcLoopProxy(std::stop_token token, GarbageCollector &gc) {
      gc.gcLoop(token);
    }
    void gcLoop(std::stop_token token);

    FramedEngine &m_engine;
    std::mutex m_listMutex;
    std::condition_variable m_waker;
    std::condition_variable m_idleWaker;
    bool m_idle = false;

    FreeList m_currentList;
    FreeList m_pendingList;
    std::jthread m_thread;
  };

  class FrameInfo final {
  public:
    enum class stat { init, recd, subd };
    FrameInfo(FramedEngine &e, FrameID index) : m_frame(e, index) {
      prepare(2);
    }
    FrameInfo(FrameInfo &&other) noexcept
        : m_frame(std::move(other.m_frame)),
          m_fences(std::move(other.m_fences)), m_used(other.m_used),
          m_completed(other.m_completed),
          m_status(std::exchange(other.m_status, stat::init)) {}
    FrameInfo &operator=(FrameInfo &&) = delete;
    ~FrameInfo() { reset(); }

    void prepare(size_t count) {
      m_fences.reserve(count);
      while (m_fences.size() < count)
        m_fences.emplace_back(m_frame.engine().context().device());
    }
    void close() noexcept {
      if (m_status != stat::recd)
        return;
      const bool pending = m_completed < m_used;
      m_status = pending ? stat::subd : stat::init;
      m_frame.engine().m_progress.close(m_frame.ordinal(), pending,
                                        m_used != 0);
    }
    void reset() {
      close();
      if (m_status == stat::subd) {
        lastFence().wait();
        m_completed = m_used;
        m_frame.engine().m_progress.complete(m_frame.ordinal());
        m_status = stat::init;
      }
    }
    void record(FrameID ordinal) {
      assert(m_status == stat::init);
      m_used = m_completed = 0;
      executionClaimed = false;
      m_frame.ordinal() = ordinal;
      m_status = stat::recd;
    }
    bool executionClaimed = false;
    size_t submissionCount() const { return m_used; }
    size_t submit(vkw::Queue &queue, vkw::SubmitInfo &si) {
      assert(m_status == stat::recd && m_used < m_fences.size());
      auto &fence = m_fences[m_used];
      fence.reset();
      queue.submit(si, fence);
      return m_used++;
    }
    bool wait(size_t index, uint64_t timeout) {
      if (index < m_completed)
        return true;
      if (!m_fences[index].wait(timeout))
        return false;
      m_completed = index + 1;
      return true;
    }
    bool isComplete(size_t index) {
      if (index < m_completed)
        return true;
      if (!m_fences[index].signaled())
        return false;
      m_completed = index + 1;
      return true;
    }
    vkw::Fence &lastFence() { return m_fences[m_used - 1]; }
    const vkw::Fence &lastFence() const { return m_fences[m_used - 1]; }

    const Frame &frame() const { return m_frame; }
    bool isRetired() const { return m_status == stat::init; }
    stat status() const { return m_status; }

    static FrameInfo &waitAny(auto &&frames) {
      for (auto &&frame : frames)
        frame.retireIfSignaled();
      auto retiredPred = [](const FrameInfo &frame) {
        return frame.isRetired();
      };
      auto foundRetired = std::ranges::find_if(frames, retiredPred);
      if (foundRetired != std::end(frames))
        return *foundRetired;

      auto submitted = frames | std::views::filter([](const FrameInfo &frame) {
                         return frame.m_status == stat::subd;
                       });
      auto fences =
          submitted | std::views::transform(
                          [](const FrameInfo &frame) -> const vkw::Fence & {
                            return frame.lastFence();
                          });
      if (!std::ranges::empty(fences))
        vkw::Fence::wait_any(std::begin(fences), std::end(fences));
      for (auto &&frame : frames)
        frame.retireIfSignaled();
      foundRetired = std::ranges::find_if(frames, retiredPred);
      assert(foundRetired != std::end(frames));
      return *foundRetired;
    }

    static void waitAll(auto &&frames) {
      auto submitted = frames | std::views::filter([](const FrameInfo &frame) {
                         return frame.m_status == stat::subd;
                       });
      auto fences =
          submitted | std::views::transform(
                          [](const FrameInfo &frame) -> const vkw::Fence & {
                            return frame.lastFence();
                          });
      if (!std::ranges::empty(fences))
        vkw::Fence::wait_all(std::begin(fences), std::end(fences));
      for (auto &&frame : frames)
        frame.retireIfSignaled();
    }

    static void waitAllTill(auto &&frames, FrameID ordinal) {
      auto submitted = frames | std::views::filter([&](const FrameInfo &frame) {
                         return frame.m_status == stat::subd &&
                                frame.m_frame.ordinal() <= ordinal;
                       });
      auto fences =
          submitted | std::views::transform(
                          [](const FrameInfo &frame) -> const vkw::Fence & {
                            return frame.lastFence();
                          });
      if (!std::ranges::empty(fences))
        vkw::Fence::wait_all(std::begin(fences), std::end(fences));
      for (auto &&frame : frames)
        frame.retireIfSignaled();
    }

  private:
    void retireIfSignaled() {
      if (m_status != stat::subd)
        return;
      if (lastFence().signaled()) {
        m_completed = m_used;
        m_frame.engine().m_progress.complete(m_frame.ordinal());
        m_status = stat::init;
      }
    }
    Frame m_frame;
    std::vector<vkw::Fence> m_fences;
    size_t m_used = 0;
    size_t m_completed = 0;
    stat m_status = stat::init;
  };

  FrameInfo &getNextFrame();

  FrameInfo &activeFrame(const Frame &frame);
  FrameInfo &validateSubmission(const Frame &frame, SubmissionID submission);
  void publishRetirement();
  size_t submit(vkw::SubmitInfo &&info, FrameInfo &frame, bool early) {
    // Leave a prepared record for finalization/recovery after every early
    // batch.
    frame.prepare(frame.submissionCount() + (early ? 2 : 1));
    return frame.submit(queue().acquire().get(), info);
  }
  bool m_recording = false;
  detail::FrameProgress m_progress;
  std::vector<FrameInfo> m_frames;
  FreeList m_freeList;
  FrameID m_retiredPrivate = 0;
  std::atomic<FrameID> m_retired = 0;
  std::atomic<FrameID> m_gcWaitingFor = 0;
  GarbageCollector m_gc;
  size_t m_nodeCounter = 0;
};

} // namespace imvk
