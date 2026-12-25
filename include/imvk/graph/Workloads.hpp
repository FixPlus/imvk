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
};

/// @brief Scene describes a named render workload. It must describe
/// framebuffer and descriptor layout and provide callbacks for materialization
/// and rendering.

class MatScene {
public:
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
    vkw::RenderingFormatInfo renderingInfo;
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
  };
  using Resolved = std::shared_ptr<const Record>;
  using Snapshot = std::unordered_map<std::string, Resolved>;

  // Replacement changes subsequent snapshots. Existing materializations retain
  // their immutable records and owned callback captures. Borrowed captures keep
  // their ordinary caller lifetime; command factory spans are call-local.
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
  mlir::FailureOr<Resolved> resolve(ir::ExternOp declaration,
                                    mlir::Operation *call = nullptr) const;
  mlir::FailureOr<Snapshot> snapshot(mlir::func::FuncOp entry) const;

private:
  Snapshot m_records;
};
} // namespace imvk::graph
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
