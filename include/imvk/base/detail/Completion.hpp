#pragma once

#include <type_traits>
#include <utility>

namespace imvk::detail {

// Owns every object needed by a submission. Allocate the owner and its future
// before submitting, then arm it only after successful submission. Destruction
// cannot release pending resources, including during exception unwinding.
template <typename T> class Completion {
  static_assert(std::is_nothrow_destructible_v<T>);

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
  // Implicitly noexcept: a failed wait terminates instead of releasing pending
  // resources. Explicit wait() still reports errors to the caller.
  ~Completion() { wait(); }

private:
  T m_value;
  bool m_pending = false;
};

} // namespace imvk::detail
