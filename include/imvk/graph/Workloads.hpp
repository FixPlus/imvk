#pragma once
#include "imvk/base/DescriptorSet.hpp"
#include "imvk/graph/Materialization.hpp"
#include "imvk/graphics/Pipeline.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/Contracts.hpp"
#include <functional>
#include <memory>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>

namespace imvk::graph {
struct FramebufferInfoFields {
  VkExtent3D extents;
  bool isSwapchain;
};

class FramebufferInfoImpl
    : public FONode<FramebufferInfoFields, fon_type::cow, FramebufferInfoImpl> {
public:
  FramebufferInfoImpl(FramedEngine &ge, MatImage refAttachment);

  FramebufferInfoFields constructNew(FramedEngine &);

private:
  FramebufferInfoFields doConstructNew(FramedEngine &ge,
                                       MatImage refAttachment);
};

class FramebufferInfo : public FONodeView<FramebufferInfoImpl> {
public:
  FramebufferInfo(auto &&...args)
      : FONodeView<FramebufferInfoImpl>(std::forward<decltype(args)>(args)...) {
  }
  // Target kind is known before first use; its extent resolves with the image.
  bool isSwapchain() const;
};

// Attachment formats resolve from their host-value nodes for the frame.
// Pipelines depend on this node, never a materialization-time snapshot.
class RenderingInfoImpl final
    : public FONode<vkw::RenderingFormatInfo, fon_type::cow,
                    RenderingInfoImpl> {
public:
  RenderingInfoImpl(FramedEngine &engine, std::span<const MatFormat> formats,
                    std::span<const ir::AttachmentContract> bindings);
  vkw::RenderingFormatInfo constructNew(FramedEngine &engine);

private:
  boost::container::small_vector<ir::AttachmentRole, 2> m_roles;
};
class RenderingInfo : public FONodeView<RenderingInfoImpl> {
public:
  RenderingInfo(auto &&...args)
      : FONodeView<RenderingInfoImpl>(std::forward<decltype(args)>(args)...) {}
};

/// @brief Scene describes a named render workload. It must describe
/// framebuffer and descriptor layout and provide callbacks for materialization
/// and rendering.

class MatScene {
public:
  // Objects are materialized once per compilation and can be released before
  // submitted GPU work completes. Own GPU resources via frame nodes and mark
  // their use while recording; keep external resources alive through
  // completion.
  virtual void onDraw(vkw::RenderPassRecorder &commands,
                      const Frame &frame) = 0;
  virtual ~MatScene() = default;
};
struct Scene final {

  /// A materialized attachment and its image metadata. Entries have the same
  /// order as Scene::attachments.
  struct MaterializedImageAttachment {
    MatImage image;
  };

  /// A type-erased descriptor together with the materialized graph resource
  /// that backs it. Resource is a variant so non-image descriptor resources can
  /// be added without making every descriptor image-specific.
  struct MaterializedDescriptor {
    using Resource = std::variant<MatImage>;

    Descriptor descriptor;
    Resource resource;

    template <typename T> const T *resourceAs() const {
      return std::get_if<T>(&resource);
    }

    const MatImage *image() const { return resourceAs<MatImage>(); }
  };

  struct MaterializationInfo {
    RenderingInfo renderingInfo;
    FramebufferInfo framebufferInfo;
    boost::container::small_vector<MaterializedImageAttachment, 2> attachments;
    boost::container::small_vector<MaterializedDescriptor, 2> descriptors;
  };

  boost::container::small_vector<ir::AttachmentContract, 2> attachments;
  boost::container::small_vector<ir::DescriptorContract, 2> descriptors;
  std::function<std::unique_ptr<MatScene>(const MaterializationEnvironment &,
                                          const MaterializationInfo &)>
      materialization;
};

class MatComputeContext {
public:
  virtual void onCompute(vkw::ComputePassRecorder &commands,
                         const Frame &frame) = 0;
  virtual ~MatComputeContext() = default;
};

/// @brief ComputeContext describes a named compute workload and
/// the pass descriptor layout and creates the object that records its kernel
/// invocations. Writable descriptors become updated image results.
struct ComputeContext final {
  using MaterializedDescriptor = Scene::MaterializedDescriptor;

  struct MaterializationInfo {
    boost::container::small_vector<MaterializedDescriptor, 2> descriptors;
  };

  boost::container::small_vector<ir::DescriptorContract, 2> descriptors;
  std::function<std::unique_ptr<MatComputeContext>(
      const MaterializationEnvironment &, const MaterializationInfo &)>
      materialization;
};

ir::WorkloadContract sceneContract(const Scene &scene);
ir::WorkloadContract computeContract(const ComputeContext &context);

// Factories run once during materialization. Copy required handles into the
// returned workload; argument spans/descriptions and factory captures are not
// retained by the runtime. FONodes handle subsequent resource reconstruction.
class WorkloadRegistry {
public:
  using HostInteger = std::function<uint64_t()>;
  using HostFormat = std::function<uint32_t()>;
  using RenderFactory = decltype(Scene::materialization);
  using ComputeFactory = decltype(ComputeContext::materialization);
  using CommandFactory = std::function<MatNode(
      const MaterializationEnvironment &, std::span<const MatImage>)>;
  using Factory = std::variant<HostInteger, HostFormat, RenderFactory,
                               ComputeFactory, CommandFactory>;
  struct Record {
    ir::WorkloadContract contract;
    Factory factory;
    Record() = default;
    Record(ir::WorkloadContract contract, Factory factory)
        : contract(std::move(contract)), factory(std::move(factory)) {}
    Record(const Record &other);
    Record &operator=(const Record &other);
    Record(Record &&) noexcept = default;
    Record &operator=(Record &&) noexcept = default;
  };
  void set(llvm::StringRef name, ir::WorkloadContract contract,
           Factory factory);
  void setHostInteger(llvm::StringRef name, HostInteger callback);
  void setHostFormat(llvm::StringRef name, HostFormat callback);
  void setScene(llvm::StringRef name, const Scene &scene);
  void setCompute(llvm::StringRef name, const ComputeContext &context);
  void setRender(llvm::StringRef name, ir::WorkloadContract contract,
                 RenderFactory factory);
  void setCompute(llvm::StringRef name, ir::WorkloadContract contract,
                  ComputeFactory factory);
  void setCommand(llvm::StringRef name, ir::WorkloadContract contract,
                  CommandFactory factory);

  // Resolves the call's declaration and checks the registered contract.
  // Returns an owned copy, independent of later registry replacement.
  // Borrowed callback captures keep their ordinary caller lifetime.
  mlir::FailureOr<Record> resolve(mlir::Operation &call) const;

private:
  std::unordered_map<std::string, Record> m_records;
};

} // namespace imvk::graph
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
