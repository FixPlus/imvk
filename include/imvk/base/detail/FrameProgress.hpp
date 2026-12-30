#pragma once
#include "imvk/base/Frame.hpp"
#include <boost/container/flat_map.hpp>
#include <boost/container/small_vector.hpp>
#include <limits>
#include <stdexcept>

namespace imvk::detail {
// Thread confined with its engine. Terminal ordinals are retained until every
// earlier ordinal is terminal, so out-of-order fence completion loses no gaps.
class FrameProgress {
public:
  enum class State { recorded, submitted, completed, cancelled };
  FrameID record() {
    if (m_last == std::numeric_limits<FrameID>::max())
      throw std::overflow_error("Frame count overflow");
    m_active.emplace(m_last + 1, State::recorded);
    return ++m_last;
  }
  // Submission acceptance alone leaves an ordinal open. Close exactly once
  // after recording, even when all accepted batches were already awaited.
  void close(FrameID id, bool pending, bool submitted) {
    if (pending)
      submit(id);
    else if (submitted)
      complete(id);
    else
      cancel(id);
  }
  void submit(FrameID id) { m_active.at(id) = State::submitted; }
  void complete(FrameID id) { finish(id, State::completed); }
  void cancel(FrameID id) { finish(id, State::cancelled); }
  void validateWait(FrameID target) const {
    if (target > m_last)
      throw std::runtime_error("waitTill() requested a frame not yet recorded");
    for (auto [id, state] : m_active) {
      if (id > target)
        break;
      if (state == State::recorded)
        throw std::runtime_error("waitTill() requested an unsubmitted frame");
    }
  }
  FrameID completedPrefix() const { return m_completed; }
  FrameID lastRecorded() const { return m_last; }

private:
  void finish(FrameID id, State terminal) {
    m_active.at(id) = terminal;
    while (!m_active.empty()) {
      auto first = m_active.begin();
      if (first->second != State::completed &&
          first->second != State::cancelled)
        break;
      m_completed = first->first;
      m_active.erase(first);
    }
  }
  FrameID m_last = 0;
  FrameID m_completed = 0;
  boost::container::small_flat_map<FrameID, State, 4> m_active;
};
} // namespace imvk::detail
