#include "imvk/graph/Materialization.hpp"
#include "Vulkan/Runtime.hpp"
#include "imvk/graph/Debug.hpp"
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"
#include <mlir/IR/Diagnostics.h>
namespace imvk::graph {
VkImageType imageTypeForExtents(VkExtent3D extents) {
  if (extents.depth > 1)
    return VK_IMAGE_TYPE_3D;
  if (extents.height > 1)
    return VK_IMAGE_TYPE_2D;
  return VK_IMAGE_TYPE_1D;
}

VkImageViewType imageViewTypeForImage(const VkImageCreateInfo &info) {
  switch (info.imageType) {
  case VK_IMAGE_TYPE_1D:
    return info.arrayLayers > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                : VK_IMAGE_VIEW_TYPE_1D;
  case VK_IMAGE_TYPE_2D:
    return info.arrayLayers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                : VK_IMAGE_VIEW_TYPE_2D;
  case VK_IMAGE_TYPE_3D:
    return VK_IMAGE_VIEW_TYPE_3D;
  default:
    return VK_IMAGE_VIEW_TYPE_MAX_ENUM;
  }
}

std::optional<VkImageType> imageTypeForViewType(VkImageViewType viewType) {
  switch (viewType) {
  case VK_IMAGE_VIEW_TYPE_1D:
  case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
    return VK_IMAGE_TYPE_1D;
  case VK_IMAGE_VIEW_TYPE_2D:
  case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
    return VK_IMAGE_TYPE_2D;
  case VK_IMAGE_VIEW_TYPE_3D:
    return VK_IMAGE_TYPE_3D;
  default:
    return std::nullopt;
  }
}

bool imageViewTypeAcceptsLayers(VkImageViewType viewType, size_t layers) {
  switch (viewType) {
  case VK_IMAGE_VIEW_TYPE_1D:
  case VK_IMAGE_VIEW_TYPE_2D:
  case VK_IMAGE_VIEW_TYPE_3D:
    return layers == 1;
  case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
  case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
    return layers > 1;
  default:
    return false;
  }
}

MaterializationContext::~MaterializationContext() = default;
MaterializationContext::MaterializationContext(
    MaterializationContext &&) noexcept = default;
void MaterializationContext::run(vkw::BufferRecorder &recorder,
                                 const Frame &frame) {
  m_moduleRuntime->run(recorder, frame);
}
void MaterializationContext::dumpResourcePlan(std::ostream &os) const {
  m_moduleRuntime->dump(os);
}
void MaterializationContext::setProfilingEnabled(bool enabled) {
  m_moduleRuntime->setProfilingEnabled(enabled);
}
const RuntimeStatistics &MaterializationContext::statistics() const {
  return m_moduleRuntime->statistics();
}
namespace {
CompiledModule compileOrThrow(mlir::ModuleOp source,
                              const CompileOptions &options) {
  if (!source)
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               "graph source module must not be null");
  std::string diagnostics;
  uint64_t sourceNode = 0;
  mlir::ScopedDiagnosticHandler handler(
      source.getContext(), [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(diagnostics);
        diagnostic.print(stream);
        stream << '\n';
        if (!sourceNode &&
            diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error)
          sourceNode = debug::sourceNode(diagnostic.getLocation());
        return mlir::success();
      });
  auto compiled = compile(source, options);
  if (mlir::failed(compiled))
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               diagnostics, sourceNode);
  return std::move(*compiled);
}
} // namespace
MaterializationContext::MaterializationContext(
    const MaterializationEnvironment &env, mlir::ModuleOp source,
    const WorkloadRegistry &registry, const CompileOptions &options)
    : MaterializationContext(env, compileOrThrow(source, options), registry) {}
MaterializationContext::MaterializationContext(
    const MaterializationEnvironment &env, CompiledModule &&compiled,
    const WorkloadRegistry &registry)
    : m_env(env), m_moduleRuntime(std::make_unique<vulkan_detail::Runtime>(
                      env, std::move(compiled), registry)) {}
const CompiledModule &MaterializationContext::compiledModule() const {
  return m_moduleRuntime->compiled();
}
const MatImage &MaterializationContext::image(llvm::StringRef name) const {
  return m_moduleRuntime->image(name);
}
const MatImage &MaterializationContext::image(mlir::Value value) const {
  return m_moduleRuntime->image(value);
}
MatImageView MaterializationContext::imageView(llvm::StringRef name) const {
  return m_moduleRuntime->view(name);
}
} // namespace imvk::graph
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
