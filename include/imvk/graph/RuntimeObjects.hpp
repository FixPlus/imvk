#pragma once
#include "imvk/base/DescriptorSet.hpp"
#include "imvk/graph/IR/Contracts.hpp"
#include "imvk/graphics/Engine.hpp"
#include <boost/compat/move_only_function.hpp>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <variant>
#include <vkw/Image.hpp>

namespace imvk::graph {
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

using MatCount = MatHostValue<uint64_t>;
using MatKind = MatHostValue<uint32_t>;

struct FramebufferInfoFields {
  VkExtent3D extents;
  bool isSwapchain;
};

class FramebufferInfoImpl
    : public FONode<FramebufferInfoFields, fon_type::cow, FramebufferInfoImpl> {
public:
  FramebufferInfoImpl(FramedEngine &ge, MatImage refAttachment,
                      bool presentationSource = false);

  bool isPresentationSource() const { return m_presentationSource; }

  FramebufferInfoFields constructNew(FramedEngine &);

private:
  bool m_presentationSource;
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
  // Pixels feed a presented output through aliases/copies/blits. This does not
  // imply swapchain storage or permission to record swapchain commands early.
  bool isPresentationSource() const;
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
class MatComputeContext {
public:
  virtual void onCompute(vkw::ComputePassRecorder &commands,
                         const Frame &frame) = 0;
  virtual ~MatComputeContext() = default;
};

/// Values written into host result slots; monostate denotes an unwritten slot.
using HostValue =
    std::variant<std::monostate, uint64_t, VkFormat, uint32_t, VkExtent3D>;
using MatHostScalar = std::variant<MatCount, MatFormat, MatKind, MatExtents>;
struct ReadbackMip {
  VkDeviceSize offset = 0, bytes = 0;
  VkExtent3D extent{};
};
struct ReadbackView {
  std::span<const std::byte> bytes;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t layers = 0;
  std::span<const ReadbackMip> mips;
};
class MatReadbackBase {
public:
  virtual FOReconstructible &node() = 0;
  // Valid only during a host callback that declares this snapshot as input.
  virtual ReadbackView read(const Frame &frame) const = 0;
  virtual void record(vkw::BufferRecorder &recorder, const Frame &frame,
                      VkCommandBuffer commands) = 0;
  virtual void makeReadable(const Frame &frame) = 0;
  virtual void hide(const Frame &frame) noexcept = 0;
  virtual VkDeviceSize byteSize(const Frame &frame) const = 0;
  virtual ~MatReadbackBase() = default;
};
inline void intrusive_ptr_add_ref(MatReadbackBase *p) {
  intrusive_ptr_add_ref(&p->node());
}
inline void intrusive_ptr_release(MatReadbackBase *p) {
  intrusive_ptr_release(&p->node());
}
using MatReadback = Ref<MatReadbackBase>;
using MatHostInput =
    std::variant<MatCount, MatFormat, MatKind, MatExtents, MatReadback>;

class MatHostContext {
public:
  // Result storage is borrowed for this invocation only. Write every slot.
  virtual void onHost(const Frame &frame, std::span<HostValue> results) = 0;
  virtual ~MatHostContext() = default;
};

/// A materialized attachment and its image metadata. Entries have the same
/// order as Scene::attachments.
struct MatImageAttachment {
  MatImage image;
};

/// A type-erased descriptor together with the materialized graph resource
/// that backs it. Resource is a variant so non-image descriptor resources can
/// be added without making every descriptor image-specific.
struct MatDescriptor {
  using Resource = std::variant<MatImage>;

  Descriptor descriptor;
  Resource resource;

  template <typename T> const T *resourceAs() const {
    return std::get_if<T>(&resource);
  }

  const MatImage *image() const { return resourceAs<MatImage>(); }
};

} // namespace imvk::graph
