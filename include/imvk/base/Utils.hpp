#pragma once

#include <cstddef>
#include <functional>
#include <iterator>

#include <algorithm>
#include <cassert>
#include <concepts>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace imvk {

/// @brief Index based table that monotonically allocates new index slots
/// starting from index 1. Upon slot deletion, index is stored in free list and
/// may be reused later to allocate slot again. Index zero is reserved and never
/// is allocated a slot and can be used as null indicator.
/// Growth invalidates references. Growth chunk must be positive; exhausted
/// integral indices throw length_error. Failed construction consumes no slot.
/// @tparam Mapped  mapped object type.
/// @tparam IT  integral type used for indices.
template <std::integral IT, typename Mapped> class LinearTable final {
public:
  static_assert(!std::same_as<IT, bool>, "linear table indices cannot be bool");
  LinearTable(size_t reserveChunkSize) : m_reserveChunkSize(reserveChunkSize) {
    if (!reserveChunkSize)
      throw std::invalid_argument("linear table growth chunk must be positive");
    // dummy node.
    m_map.emplace_back();
  };

  /// @brief Constructs new element in-place.
  /// @param args - parameters of Mapped object constructor.
  /// @return pair of slot index and reference to constructed Mapped object
  std::tuple<IT, Mapped &> emplace(auto &&...args) {
    if (!m_freeList.empty()) {
      auto index = m_freeList.back();
      auto &value = m_map[index].emplace(std::forward<decltype(args)>(args)...);
      m_freeList.pop_back();
      return {index, value};
    }
    auto index = m_growOnce();
    try {
      return {index,
              m_map[index].emplace(std::forward<decltype(args)>(args)...)};
    } catch (...) {
      m_map.pop_back();
      throw;
    }
  }

  /// @brief Checks if slot with specified index is registered. For index zero
  /// always returns false.
  /// @param index to be examined.
  /// @return true if slot is registered.
  bool contains(IT index) const {
    return index > 0 && static_cast<size_t>(index) < m_map.size() &&
           m_map[index];
  }

  /// @brief Erased slot with specified index. Slot must be registered.
  /// @param index
  void erase(IT index) {
    assert(contains(index));
    m_freeList.push_back(index);
    m_map[index].reset();
  }

  /// @brief Gets reference to object in #index slot. Slot must be registered.
  /// @param index
  /// @return reference to Mapped object
  Mapped &at(IT index) {
    assert(contains(index));
    return *m_map[index];
  }

  /// @brief Gets reference to object in #index slot. Slot must be registered.
  /// @param index
  /// @return const reference to Mapped object
  const Mapped &at(IT index) const {
    assert(contains(index));
    return *m_map[index];
  }

  /// @brief Gets range of all registered slots in order.
  /// @return range of pairs (index, reference to Mapped element)
  auto items() {
    return std::ranges::iota_view{size_t{1}, m_map.size()} |
           std::views::filter(
               [this](auto &&i) -> bool { return m_map[i].has_value(); }) |
           std::views::transform([this](auto &&i) -> std::tuple<IT, Mapped &> {
             return {static_cast<IT>(i), *m_map[i]};
           });
  }

  /// @brief Gets range of all registered slots in order.
  /// @return range of pairs (index, constreference to Mapped element)
  auto items() const {
    return std::ranges::iota_view{size_t{1}, m_map.size()} |
           std::views::filter(
               [this](auto &&i) -> bool { return m_map[i].has_value(); }) |
           std::views::transform(
               [this](auto &&i) -> std::tuple<IT, const Mapped &> {
                 return {static_cast<IT>(i), *m_map[i]};
               });
  }

  void clear() {
    m_map.resize(1);
    m_freeList.clear();
  }

private:
  IT m_growOnce() {
    if (!std::in_range<IT>(m_map.size()) || m_map.size() == m_map.max_size())
      throw std::length_error("linear table index space exhausted");
    if (m_map.size() == m_map.capacity())
      m_map.reserve(m_map.size() + std::min(m_reserveChunkSize,
                                            m_map.max_size() - m_map.size()));
    IT ret = static_cast<IT>(m_map.size());
    m_map.resize(m_map.size() + 1u);
    return ret;
  }
  std::vector<std::optional<Mapped>> m_map;
  std::vector<IT> m_freeList;
  const size_t m_reserveChunkSize;
};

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
      try {
        m_elementTable.emplace(ret.first, m_elementList.begin());
      } catch (...) {
        m_elementList.pop_front();
        throw;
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
