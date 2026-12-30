#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace vkw {
class SubmitInfo;
}

#include <boost/intrusive_ptr.hpp>

#include <memory>

namespace imvk {

class FramedEngine;
using FrameID = unsigned;

/// Borrowed completion identity, valid only in its originating frame callback.
struct SubmissionID {
  const FramedEngine *engine = nullptr;
  FrameID slot = 0;
  FrameID ordinal = 0;
  size_t index = 0;
};
class FONodeBase;

template <typename T> using Ref = boost::intrusive_ptr<T>;

/// @brief Controls capture of commands to be submitted for frame render and
/// manages lifetimes of resources used in those commands.
class Frame final {
public:
  /// @brief Constructs frame #id for specified engine.
  /// @param engine
  /// @param id
  Frame(FramedEngine &engine, FrameID id) : m_engine(&engine), m_id(id) {}
  Frame(Frame &&) = default;
  Frame &operator=(Frame &&) = default;

  /// @return the engine this frame is registered in.
  FramedEngine &engine() const { return *m_engine; }

  /// @return id of this frame. Is unique for each frame.
  const FrameID &id() const { return m_id; }

  /// @return id of this frame. Is unique for each frame.
  const auto &ordinal() const { return m_ordinal; }
  /// @return id of this frame. Is unique for each frame.
  auto &ordinal() { return m_ordinal; }

  /// Submit immediately. Early submissions must not access the swapchain image.
  SubmissionID submit(vkw::SubmitInfo info) const;
  bool wait(SubmissionID submission, uint64_t timeoutNs = UINT64_MAX) const;
  bool isComplete(SubmissionID submission) const;
  /// Wait for accepted work without closing recording or retiring frame
  /// objects.
  void waitSubmitted() const;

private:
  FramedEngine *m_engine;
  FrameID m_id;
  FrameID m_ordinal = 0;
};

template <typename T> using FObject = std::pair<T, FrameID>;

} // namespace imvk