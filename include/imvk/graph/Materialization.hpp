#pragma once
#include "imvk/base/Object.hpp"
#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/RuntimeStatistics.hpp"
#include "imvk/graphics/Engine.hpp"
#include <boost/compat/move_only_function.hpp>
#include <cassert>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vkw/Image.hpp>

namespace imvk::graph {
namespace vulkan_detail {
class Runtime;
}
class MaterializationError : public std::runtime_error {
public:
  enum class Code {
    invalidWorkflow,
    unsupportedExecution,
    missingCallback,
    invalidDynamicValue
  };
  MaterializationError(Code code, std::string message, uint64_t source = 0,
                       std::optional<size_t> operation = std::nullopt)
      : std::runtime_error(std::move(message)), m_code(code), m_source(source),
        m_operation(operation) {}
  Code code() const noexcept { return m_code; }
  uint64_t sourceNode() const noexcept { return m_source; }
  std::optional<size_t> operation() const noexcept { return m_operation; }

  // Attach missing provenance without replacing existing context or the
  // message.
  void attachContext(uint64_t source, size_t operation) noexcept {
    if (!m_source)
      m_source = source;
    if (!m_operation)
      m_operation = operation;
  }

private:
  Code m_code;
  uint64_t m_source;
  std::optional<size_t> m_operation;
};

class MaterializationContext;
class WorkloadRegistry;

using MatNode = boost::compat::move_only_function<void(
    vkw::BufferRecorder &recorder, const imvk::Frame &frame)>;

class MatImageBase {
public:
  MatImageBase(imvk::fon_type type) : m_type(type) {}
  virtual FOReconstructible &node() = 0;
  virtual VkImage image(FrameID id) const = 0;
  virtual VkImage useImage(const Frame &id) = 0;
  virtual const VkImageCreateInfo &info() const = 0;
  imvk::fon_type type() const { return m_type; }
  virtual ~MatImageBase() = default;

  operator FONodeBase &() { return node(); }

private:
  imvk::fon_type m_type;
};

inline void intrusive_ptr_add_ref(MatImageBase *p) {
  assert(p);
  intrusive_ptr_add_ref(&p->node());
}
inline void intrusive_ptr_release(MatImageBase *p) {
  assert(p);
  intrusive_ptr_release(&p->node());
}

using MatImage = Ref<MatImageBase>;

class MatImageViewBase {
public:
  MatImageViewBase(imvk::fon_type type) : m_type(type) {}
  virtual FOReconstructible &node() = 0;
  virtual VkImageView view(FrameID id) const = 0;
  virtual VkImageView useView(const Frame &id) = 0;
  virtual const VkImageViewCreateInfo &info() const = 0;
  imvk::fon_type type() const { return m_type; }
  virtual ~MatImageViewBase() = default;
  operator FONodeBase &() { return node(); }

private:
  imvk::fon_type m_type;
};

inline void intrusive_ptr_add_ref(MatImageViewBase *p) {
  assert(p);
  intrusive_ptr_add_ref(&p->node());
}

inline void intrusive_ptr_release(MatImageViewBase *p) {
  assert(p);
  intrusive_ptr_release(&p->node());
}

using MatImageView = Ref<MatImageViewBase>;

template <typename T>
class MatHostValueImpl
    : public FONode<T, imvk::fon_type::cow, MatHostValueImpl<T>> {
public:
  using CallbackFn = boost::compat::move_only_function<T(
      FramedEngine &, MatHostValueImpl<T> &)>;
  MatHostValueImpl(
      FramedEngine &engine,
      CallbackFn &&fn = [](FramedEngine &,
                           MatHostValueImpl<T> &) { return T{}; },
      FOUses &&uses = {})
      : FONode<T, imvk::fon_type::cow, MatHostValueImpl<T>>(engine,
                                                            std::move(uses)),
        fn(std::move(fn)) {}
  MatHostValueImpl(
      FramedEngine &engine, T value,
      CallbackFn &&fn = [](FramedEngine &,
                           MatHostValueImpl<T> &) { return T{}; },
      FOUses &&uses = {})
      : FONode<T, imvk::fon_type::cow, MatHostValueImpl<T>>(engine, value,
                                                            std::move(uses)),
        fn(std::move(fn)) {}
  T constructNew(FramedEngine &engine) {
    return std::invoke(fn, engine, *this);
  }
  CallbackFn fn;
};

template <typename T>
class MatHostValue : public FONodeView<MatHostValueImpl<T>> {
public:
  MatHostValue(auto &&...args)
      : FONodeView<MatHostValueImpl<T>>(std::forward<decltype(args)>(args)...) {
  }

  void reset(FramedEngine &engine, T newVal) const { (*this)->replace(newVal); }
};

using MatFormat = MatHostValue<VkFormat>;

using MatExtents = MatHostValue<VkExtent3D>;

VkImageType imageTypeForExtents(VkExtent3D extents);
VkImageViewType imageViewTypeForImage(const VkImageCreateInfo &info);
std::optional<VkImageType> imageTypeForViewType(VkImageViewType viewType);
bool imageViewTypeAcceptsLayers(VkImageViewType viewType, size_t layers);

class MaterializationEnvironment {
public:
  MaterializationEnvironment(GraphicsEngine &ge) : m_ge(ge) {}

  GraphicsEngine &engine() const { return m_ge; }

  virtual ~MaterializationEnvironment() = default;

private:
  GraphicsEngine &m_ge;
};

// Owns a frozen compiled module and runtime handles. Keep its MLIR context and
// borrowed environment/callback state alive through use, and flush recorded
// work before releasing borrowed state. Release frame handles before the
// engine.
class MaterializationContext {
public:
  MaterializationContext(const MaterializationEnvironment &env,
                         mlir::ModuleOp source,
                         const WorkloadRegistry &registry,
                         const CompileOptions &options = {});
  MaterializationContext(const MaterializationEnvironment &env,
                         CompiledModule &&compiled,
                         const WorkloadRegistry &registry);
  ~MaterializationContext();
  MaterializationContext(const MaterializationContext &) = delete;
  MaterializationContext &operator=(const MaterializationContext &) = delete;
  MaterializationContext(MaterializationContext &&) noexcept;
  MaterializationContext &operator=(MaterializationContext &&) = delete;
  const CompiledModule &compiledModule() const;
  const MatImage &image(llvm::StringRef name) const;
  const MatImage &image(mlir::Value compiledValue) const;
  MatImageView imageView(llvm::StringRef name) const;
  // Recording the same context recursively is rejected. Independent contexts
  // may record into the same frame; callbacks must not destroy their context.
  void run(vkw::BufferRecorder &recorder, const Frame &frame);
  const MaterializationEnvironment &env() const { return m_env; }
  void dumpResourcePlan(std::ostream &os) const;
  void setProfilingEnabled(bool enabled);
  // Engine-thread inspection between run() calls. The next run replaces this
  // snapshot and invalidates references to it; copy it to retain a frame.
  const RuntimeStatistics &statistics() const;

private:
  const MaterializationEnvironment &m_env;
  std::unique_ptr<vulkan_detail::Runtime> m_moduleRuntime;
};
} // namespace imvk::graph
