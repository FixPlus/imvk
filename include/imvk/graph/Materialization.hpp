#pragma once

#include <cassert>
#include <cstddef>

#include <functional>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "imvk/base/Object.hpp"
#include "imvk/graph/Attributes.hpp"
#include "imvk/graph/Context.hpp"
#include "imvk/graphics/Engine.hpp"

#include <boost/compat/function_ref.hpp>
#include <boost/compat/move_only_function.hpp>

#include <ostream>
#include <stdexcept>
#include <variant>
#include <vkw/Image.hpp>

#if defined(IMVK_HAS_MLIR_COMPILER)
#include "imvk/graph/Compilation.hpp"
#endif

namespace imvk::graph {
class MaterializationError : public std::runtime_error {
public:
  enum class Code {
    invalidWorkflow,
    unsupportedExecution,
    missingCallback,
    invalidDynamicValue
  };
  MaterializationError(Code code, std::string message)
      : std::runtime_error(std::move(message)), m_code(code) {}
  Code code() const noexcept { return m_code; }

private:
  Code m_code;
};

class MaterializationContext;
#if defined(IMVK_HAS_MLIR_COMPILER)
class WorkloadRegistry;
namespace vulkan_detail {
class Runtime;
}
#endif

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

using MatIntegerScalar = MatHostValue<size_t>;

using MatFormat = MatHostValue<VkFormat>;

using MatExtents = MatHostValue<VkExtent3D>;

struct ImageValueBinding {
  VkImageViewCreateInfo viewInfo{};
  Value *def;
  ImageValueBinding(Value *d = nullptr) : def(d) {}
};

struct ImageValueChain {
  VkImageCreateInfo imageInfo{};
  boost::container::small_vector<ImageValueBinding, 2> chain;
  bool presented = false;
};

VkImageType imageTypeForExtents(VkExtent3D extents);
VkImageViewType imageViewTypeForImage(const VkImageCreateInfo &info);
std::optional<VkImageType> imageTypeForViewType(VkImageViewType viewType);
bool imageViewTypeAcceptsLayers(VkImageViewType viewType, size_t layers);

std::vector<ImageValueChain> materializeImageValueChains(Workflow &wf);
// Validates before analysis, lowers the graph, and validates generated IR in
// Debug.
std::vector<ImageValueChain> prepareWorkflowForMaterialization(Workflow &wf);

// Owns lowered IR and its image plan. The source remains editable and may be
// destroyed; its graph Context and borrowed Scene/ComputeContext/callback state
// must outlive the compiled plan. Compilation is repeatable and thread
// confined.
class CompiledWorkflow {
public:
  explicit CompiledWorkflow(const Workflow &source);
  CompiledWorkflow(const CompiledWorkflow &) = delete;
  CompiledWorkflow &operator=(const CompiledWorkflow &) = delete;
  CompiledWorkflow(CompiledWorkflow &&) noexcept = default;
  CompiledWorkflow &operator=(CompiledWorkflow &&) noexcept = default;
  const Workflow &workflow() const { return m_workflow; }
  std::span<const ImageValueChain> imageChains() const { return m_chains; }

private:
  friend class MaterializationContext;
  Workflow m_workflow;
  std::vector<ImageValueChain> m_chains;
};

class MaterializationEnvironment {
public:
  MaterializationEnvironment(GraphicsEngine &ge) : m_ge(ge) {}

  GraphicsEngine &engine() const { return m_ge; }

  virtual ~MaterializationEnvironment() = default;

private:
  GraphicsEngine &m_ge;
};

class MaterializationContext {
public:
  // Owns the compiled plan and runtime objects. Borrowed environment/callback
  // state must survive the context and its recorded work; flush before
  // releasing that state. Release frame-object handles before destroying the
  // engine.
  MaterializationContext(const MaterializationEnvironment &env,
                         const Workflow &source);
  MaterializationContext(const MaterializationEnvironment &env,
                         CompiledWorkflow &&compiled);
  ~MaterializationContext();
  MaterializationContext(const MaterializationContext &) = delete;
  MaterializationContext &operator=(const MaterializationContext &) = delete;
  MaterializationContext(MaterializationContext &&) noexcept;
  MaterializationContext &operator=(MaterializationContext &&) = delete;
  const Workflow &workflow() const {
    if (!m_compiled)
      throw std::logic_error("this materialization owns an MLIR module");
    return m_compiled->workflow();
  }
#if defined(IMVK_HAS_MLIR_COMPILER)
  MaterializationContext(const MaterializationEnvironment &env,
                         mlir::ModuleOp source,
                         const WorkloadRegistry &registry,
                         const CompileOptions &options = {});
  MaterializationContext(const MaterializationEnvironment &env,
                         CompiledModule &&compiled,
                         const WorkloadRegistry &registry);
  const CompiledModule &compiledModule() const;
  const MatImage &image(llvm::StringRef name) const;
  const MatImage &image(mlir::Value compiledValue) const;
  MatImageView imageView(llvm::StringRef name) const;
#endif
  template <typename T> using MatMap = std::unordered_map<Value *, T>;

  bool startsImageChain(Value &val);
  bool isPresentedImageChain(Value &val);
  const VkImageCreateInfo &chainImageTemplate(Value &val);
  void materializeImageChain(Value &val, const MatImage &image);
  void materializeNode(Node &n, MatNode &&action);

  template <typename T> const T &get(const Value &v) const {
    return std::get<MatMap<T>>(m_mats).at(const_cast<Value *>(&v));
  }
  template <typename T> bool has(const Value &v) const {
    return std::get<MatMap<T>>(m_mats).contains(const_cast<Value *>(&v));
  }
  template <typename T> void materialize(Value &v, T &&obj) {
    std::get<MatMap<std::remove_reference_t<T>>>(m_mats).insert(
        {&v, std::forward<T>(obj)});
  }

  void run(vkw::BufferRecorder &recorder, const imvk::Frame &frame);
  const MaterializationEnvironment &env() const { return m_env; }
  void dumpImageChains(std::ostream &os) const;

private:
  std::optional<CompiledWorkflow> m_compiled;
  const MaterializationEnvironment &m_env;
  std::tuple<MatMap<MatImage>, MatMap<MatImageView>, MatMap<MatIntegerScalar>,
             MatMap<MatFormat>, MatMap<MatExtents>>
      m_mats;
  std::unordered_map<Value *, ImageValueChain> m_chains;
  std::unordered_map<Node *, MatNode> m_nodes;
  std::vector<MatNode *> m_submissions;
#if defined(IMVK_HAS_MLIR_COMPILER)
  std::unique_ptr<vulkan_detail::Runtime> m_moduleRuntime;
#endif
};

} // namespace imvk::graph
