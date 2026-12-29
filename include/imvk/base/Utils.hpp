#pragma once

#include <cstddef>
#include <functional>
#include <iterator>

#include <boost/scope/scope_fail.hpp>
#include <cassert>
#include <concepts>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace imvk {

enum class CachePolicy { LRU };

template <typename Key, std::movable T, CachePolicy Policy = CachePolicy::LRU,
          std::default_initializable KeyHash = std::hash<Key>>
class Cache {};

template <typename Key, std::movable T, std::default_initializable KeyHash>
class Cache<Key, T, CachePolicy::LRU, KeyHash> final {
public:
  Cache(size_t size) : m_size(size) {
    if (!size)
      throw std::invalid_argument("cache capacity must be positive");
  }

  template <std::convertible_to<Key> KeyLike>
  T &get(KeyLike &&key, auto &&...args) {
    if (!m_elementTable.contains(key)) {
      auto &ret = m_elementList.emplace_front(
          std::piecewise_construct,
          std::forward_as_tuple(std::forward<KeyLike>(key)),
          std::forward_as_tuple(std::forward<decltype(args)>(args)...));
      {
        boost::scope::scope_fail rollback{
            [this] { m_elementList.pop_front(); }};
        m_elementTable.emplace(ret.first, m_elementList.begin());
      }
      if (m_elementTable.size() > m_size)
        m_remove_last();
      return ret.second;
    }
    auto elemIt = m_elementTable.at(key);
    m_move_forward(elemIt);
    return elemIt->second;
  }

  template <std::convertible_to<Key> KeyLike>
  T &replace(KeyLike &&key, auto &&...args) {
    assert(m_elementTable.contains(key));
    auto elemIt = m_elementTable.at(key);
    T Tmp{std::forward<decltype(args)>(args)...};
    std::swap(elemIt->second, Tmp);
    return elemIt->second;
  }

  void clear() {
    m_elementTable.clear();
    m_elementList.clear();
  }

  auto size() const { return m_elementTable.size(); }

private:
  using ListType = std::list<std::pair<Key, T>>;
  void m_move_forward(ListType::iterator it) {
    m_elementList.splice(m_elementList.begin(), m_elementList, it);
  }
  void m_remove_last() {
    auto last = std::prev(m_elementList.end());
    m_elementTable.erase(last->first);
    m_elementList.erase(last);
  }
  const size_t m_size;

  std::list<std::pair<Key, T>> m_elementList;
  std::unordered_map<Key, typename ListType::iterator, KeyHash> m_elementTable;
};

// The registry must outlive all callers and returned references. Each live
// thread has a distinct entry, even when the OS recycles a thread ID. Entries
// from exited threads are reclaimed lazily by the next get(), or at
// destruction. Construction/registry access is synchronized; each T remains
// thread confined.
template <typename T> class PerThreadStorage {
public:
  template <typename... Args> T &get(Args &&...args) {
    const auto &lifetime = threadLifetime();
    std::lock_guard lock(m_mutex);
    std::erase_if(m_storage, [](const auto &entry) {
      return entry.second.lifetime.expired();
    });
    return m_storage
        .try_emplace(std::this_thread::get_id(), lifetime,
                     std::forward<Args>(args)...)
        .first->second.value;
  }

private:
  static const std::shared_ptr<int> &threadLifetime() {
    // This non-frame token is shared with weak registry entries solely to
    // detect thread exit; frame ownership/retirement does not apply here.
    thread_local const auto token = std::make_shared<int>(0);
    return token;
  }
  struct Entry {
    template <typename... Args>
    Entry(const std::shared_ptr<int> &token, Args &&...args)
        : lifetime(token), value(std::forward<Args>(args)...) {}
    std::weak_ptr<int> lifetime;
    T value;
  };
  std::mutex m_mutex;
  std::unordered_map<std::thread::id, Entry> m_storage;
};

} // namespace imvk
