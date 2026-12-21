#pragma once

#include <exception>
#include <utility>

namespace imvk::detail {

// Owns every object needed by a submission. Allocate the owner and its future
// before submitting, then arm it only after successful submission. Destruction
// cannot release pending resources, including during exception unwinding.
template <typename T> class Completion {
public:
  template <typename... Args>
  explicit Completion(Args &&...args) : m_value(std::forward<Args>(args)...) {}
  Completion(const Completion &) = delete;
  Completion &operator=(const Completion &) = delete;
  T &value() { return m_value; }
  void arm() noexcept { m_pending = true; }
  void wait() {
    if (m_pending) {
      m_value.wait();
      m_pending = false;
    }
  }
  ~Completion() noexcept {
    try {
      wait();
    } catch (...) {
      // A failed wait cannot prove it is safe to free pending GPU resources.
      // Explicit future.get() reports the error; a failed cleanup is fatal.
      std::terminate();
    }
  }

private:
  T m_value;
  bool m_pending = false;
};

} // namespace imvk::detail
