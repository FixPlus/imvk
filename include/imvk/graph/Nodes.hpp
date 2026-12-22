#pragma once

#include <cstddef>

#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "imvk/graph/Context.hpp"
#include "imvk/graph/Materialization.hpp"
#include "imvk/graph/Node.hpp"
#include "imvk/graph/Types.hpp"

#include "imvk/base/DescriptorSet.hpp"
#include "imvk/graphics/Pipeline.hpp"

#include <array>
#include <span>
#include <variant>

#include <vkw/CommandRecorder.hpp>

namespace imvk::graph {

// Source nodes

template <typename Ty> class Constant {};

template <> class Constant<IntegerScalarTy> : public Node {
public:
  Constant(Context &ctx, auto &&v)
      : Node(ctx, Node::EmptyUses,
             std::array{Node::Def{&ctx.types().get<IntegerScalarTy>(),
                                  new BasicDefInfo{"value"}}}),
        value(static_cast<size_t>(v)) {}
  size_t value;
  size_t getValue() const { return value; }
  void setValue(size_t newValue) { value = newValue; }
  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "constant"; }
  void dumpAttributes(std::ostream &os) const final { os << value; }
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  Constant(size_t v) : value(v) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new Constant(value)};
  }
};

template <> class Constant<FormatTy> : public Node {
public:
  Constant(Context &ctx, VkFormat v)
      : Node(ctx, Node::EmptyUses,
             std::array{Node::Def{&ctx.types().get<FormatTy>(),
                                  new BasicDefInfo{"value"}}}),
        value(v) {}
  VkFormat value;
  VkFormat getValue() const { return value; }
  void setValue(VkFormat newValue) { value = newValue; }
  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "constant"; }
  void dumpAttributes(std::ostream &os) const final { os << value; }
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  Constant(VkFormat v) : value(v) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new Constant(value)};
  }
};

template <> class Constant<ExtentsTy> : public Node {
public:
  Constant(Context &ctx, VkExtent3D v)
      : Node(ctx, Node::EmptyUses,
             std::array{Node::Def{&ctx.types().get<ExtentsTy>(),
                                  new BasicDefInfo{"value"}}}),
        value(v) {}
  VkExtent3D value;
  VkExtent3D getValue() const { return value; }
  void setValue(VkExtent3D newValue) { value = newValue; }
  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "constant"; }
  void dumpAttributes(std::ostream &os) const final { os << value; }
  bool hasVisibleSideEffects() const final { return false; }

  bool materialize(MaterializationContext &ctx) final;

private:
  Constant(VkExtent3D v) : value(v) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new Constant(value)};
  }
};

class ScreenExtents : public Node {
public:
  ScreenExtents(Context &ctx)
      : Node(ctx, Node::EmptyUses,
             std::array{Node::Def{&ctx.types().get<ExtentsTy>(),
                                  new BasicDefInfo{"extents"}}}) {}
  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "screen_extents"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  ScreenExtents() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new ScreenExtents()};
  }
};

/// Produces the extent of the next mip level. Each component is divided by two
/// using integer division and clamped to one.
class HalfExtents : public Node {
public:
  HalfExtents(Context &ctx)
      : Node(ctx,
             std::array{Node::Use{nullptr, &ctx.types().get<ExtentsTy>(),
                                  new BasicUseInfo{"extents"}}},
             std::array{Node::Def{&ctx.types().get<ExtentsTy>(),
                                  new BasicDefInfo{"extents"}}}) {}
  HalfExtents(Context &ctx, Value &extents)
      : Node(ctx, std::array{Node::Use{&extents, new BasicUseInfo{"extents"}}},
             std::array{Node::Def{&ctx.types().get<ExtentsTy>(),
                                  new BasicDefInfo{"extents"}}}) {}
  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "half_extents"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  HalfExtents() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new HalfExtents()};
  }
};

template <typename Ty> class Dynamic {};

template <> class Dynamic<IntegerScalarTy> : public Node {
public:
  Dynamic(Context &ctx, auto &&p)
      : Node(ctx, Node::EmptyUses,
             std::array{Node::Def{&ctx.types().get<IntegerScalarTy>(),
                                  new BasicDefInfo{"value"}}}),
        producer(std::forward<decltype(p)>(p)) {}
  std::function<size_t()> producer;
  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "dynamic"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  Dynamic(std::function<size_t()> p) : producer(std::move(p)) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new Dynamic(producer)};
  }
};

template <> class Dynamic<FormatTy> : public Node {
public:
  Dynamic(Context &ctx, auto &&p)
      : Node(ctx, Node::EmptyUses,
             std::array{Node::Def{&ctx.types().get<FormatTy>(),
                                  new BasicDefInfo{"value"}}}),
        producer(std::forward<decltype(p)>(p)) {}
  std::function<VkFormat()> producer;
  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "dynamic"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  Dynamic(std::function<VkFormat()> p) : producer(std::move(p)) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new Dynamic(producer)};
  }
};

class MakeImage : public Node {
public:
  MakeImage(Context &ctx)
      : Node(ctx,
             std::array{Node::Use{nullptr, &ctx.types().get<ExtentsTy>(),
                                  new BasicUseInfo{"extents"}},
                        Node::Use{nullptr, &ctx.types().get<FormatTy>(),
                                  new BasicUseInfo{"format"}},
                        Node::Use{nullptr, &ctx.types().get<IntegerScalarTy>(),
                                  new BasicUseInfo{"layers"}},
                        Node::Use{nullptr, &ctx.types().get<IntegerScalarTy>(),
                                  new BasicUseInfo{"mip levels"}}},
             std::array{
                 Node::Def{&ctx.types().get<ImageTy>(),
                           new ImageDefInfo{ImageAccessInfo{}, "image"}}}) {}
  MakeImage(Context &ctx, Value &extents, Value &format, Value &layers,
            Value &mips)
      : Node(ctx,
             std::array{Node::Use{&extents, new BasicUseInfo{"extents"}},
                        Node::Use{&format, &ctx.types().get<FormatTy>(),
                                  new BasicUseInfo{"format"}},
                        Node::Use{&layers, new BasicUseInfo{"layers"}},
                        Node::Use{&mips, new BasicUseInfo{"mip levels"}}},
             std::array{
                 Node::Def{&ctx.types().get<ImageTy>(),
                           new ImageDefInfo{ImageAccessInfo{}, "image"}}}) {}
  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final;
  std::string_view name() const final { return "make_image"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }

  bool materialize(MaterializationContext &ctx) final;

private:
  MakeImage() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new MakeImage()};
  }
};

// Attribute read nodes.

class GetExtents : public Node {
public:
  GetExtents(Context &ctx)
      : Node(
            ctx,
            std::array{Node::Use{nullptr, &ctx.types().get<ImageTy>(),
                                 new ImageUseInfo{ImageAccessInfo{}, "image"}}},
            std::array{Node::Def{&ctx.types().get<ExtentsTy>(),
                                 new BasicDefInfo{"extents"}}}) {}
  GetExtents(Context &ctx, Value &image)
      : Node(ctx,
             std::array{Node::Use{
                 &image, new ImageUseInfo{ImageAccessInfo{}, "image"}}},
             std::array{Node::Def{&ctx.types().get<ExtentsTy>(),
                                  new BasicDefInfo{"extents"}}}) {}

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "get_extents"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  GetExtents() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new GetExtents()};
  }
};

#if 0
class GetFormat : public Node {
public:
  GetFormat(Value &image);
};


class GetLayers : public Node {
public:
  GetLayers(Value &image);
};

class GetMips : public Node {
public:
  GetMips(Value &image);
};
#endif

// Copy and barriers.

template <typename T> class Clone {};
template <typename T> class Copy {};

class AssumeCompatibleFormat : public Node {
public:
  AssumeCompatibleFormat(Context &ctx)
      : Node(
            ctx,
            std::array{Node::Use{nullptr, &ctx.types().get<ImageTy>(),
                                 new ImageUseInfo{ImageAccessInfo{}, "image"}}},
            std::array{
                Node::Def{&ctx.types().get<ImageTy>(),
                          new ImageDefInfo{ImageAccessInfo{}, "image"}}}) {}
  AssumeCompatibleFormat(Context &ctx, Value &image)
      : Node(
            ctx,
            std::array{Node::Use{&image,
                                 new ImageUseInfo{ImageAccessInfo{}, "image"}}},
            std::array{Node::Def{
                &image.type(), new ImageDefInfo{ImageAccessInfo{}, "image"}}}) {
  }

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "assume_compatible_format"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  AssumeCompatibleFormat() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new AssumeCompatibleFormat()};
  }
};

class AssumeCompatibleExtents : public Node {
public:
  AssumeCompatibleExtents(Context &ctx)
      : Node(
            ctx,
            std::array{Node::Use{nullptr, &ctx.types().get<ImageTy>(),
                                 new ImageUseInfo{ImageAccessInfo{}, "image"}}},
            std::array{
                Node::Def{&ctx.types().get<ImageTy>(),
                          new ImageDefInfo{ImageAccessInfo{}, "image"}}}) {}
  AssumeCompatibleExtents(Context &ctx, Value &image)
      : Node(
            ctx,
            std::array{Node::Use{&image,
                                 new ImageUseInfo{ImageAccessInfo{}, "image"}}},
            std::array{Node::Def{
                &image.type(), new ImageDefInfo{ImageAccessInfo{}, "image"}}}) {
  }

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "assume_compatible_extents"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  AssumeCompatibleExtents() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new AssumeCompatibleExtents()};
  }
};

class ResizeImage : public Node {
public:
  ResizeImage(Context &ctx, std::optional<VkImageType> imageType = std::nullopt)
      : Node(ctx,
             std::array{
                 Node::Use{
                     nullptr, &ctx.types().get<ImageTy>(),
                     new ImageUseInfo{
                         ImageAccessInfo{
                             .accessFlags = VK_ACCESS_MEMORY_READ_BIT,
                             .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                             .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                         "image"}},
                 Node::Use{nullptr, &ctx.types().get<ExtentsTy>(),
                           new BasicUseInfo{"extents"}}},
             std::array{Node::Def{
                 &ctx.types().get<ImageTy>(),
                 new ImageDefInfo{
                     ImageAccessInfo{
                         .accessFlags = VK_ACCESS_MEMORY_WRITE_BIT,
                         .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                     "image"}}}),
        m_imageType(imageType) {}
  ResizeImage(Context &ctx, Value &image, Value &extents,
              std::optional<VkImageType> imageType = std::nullopt)
      : Node(ctx,
             std::array{
                 Node::Use{
                     &image,
                     new ImageUseInfo{
                         ImageAccessInfo{
                             .accessFlags = VK_ACCESS_MEMORY_READ_BIT,
                             .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                             .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                         "image"}},
                 Node::Use{&extents, &ctx.types().get<ExtentsTy>(),
                           new BasicUseInfo{"extents"}}},
             std::array{Node::Def{
                 &image.type(),
                 new ImageDefInfo{
                     ImageAccessInfo{
                         .accessFlags = VK_ACCESS_MEMORY_WRITE_BIT,
                         .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                     "image"}}}),
        m_imageType(imageType) {}

  std::optional<VkImageType> getImageType() const { return m_imageType; }
  void setImageType(std::optional<VkImageType> imageType) {
    m_imageType = imageType;
  }

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "resize_image"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  explicit ResizeImage(std::optional<VkImageType> imageType)
      : m_imageType(imageType) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new ResizeImage(m_imageType)};
  }
  std::optional<VkImageType> m_imageType;
};

class ConvertResizeImage : public Node {
public:
  ConvertResizeImage(Context &ctx,
                     std::optional<VkImageType> imageType = std::nullopt)
      : Node(ctx,
             std::array{
                 Node::Use{
                     nullptr, &ctx.types().get<ImageTy>(),
                     new ImageUseInfo{
                         ImageAccessInfo{
                             .accessFlags = VK_ACCESS_MEMORY_READ_BIT,
                             .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                             .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                         "image"}},
                 Node::Use{nullptr, &ctx.types().get<ExtentsTy>(),
                           new BasicUseInfo{"extents"}},
                 Node::Use{nullptr, &ctx.types().get<FormatTy>(),
                           new BasicUseInfo{"format"}}},
             std::array{Node::Def{
                 &ctx.types().get<ImageTy>(),
                 new ImageDefInfo{
                     ImageAccessInfo{
                         .accessFlags = VK_ACCESS_MEMORY_WRITE_BIT,
                         .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                     "image"}}}),
        m_imageType(imageType) {}
  ConvertResizeImage(Context &ctx, Value &image, Value &extents, Value &format,
                     std::optional<VkImageType> imageType = std::nullopt)
      : Node(ctx,
             std::array{
                 Node::Use{
                     &image,
                     new ImageUseInfo{
                         ImageAccessInfo{
                             .accessFlags = VK_ACCESS_MEMORY_READ_BIT,
                             .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                             .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                         "image"}},
                 Node::Use{&extents, &ctx.types().get<ExtentsTy>(),
                           new BasicUseInfo{"extents"}},
                 Node::Use{&format, &ctx.types().get<FormatTy>(),
                           new BasicUseInfo{"format"}}},
             std::array{Node::Def{
                 &image.type(),
                 new ImageDefInfo{
                     ImageAccessInfo{
                         .accessFlags = VK_ACCESS_MEMORY_WRITE_BIT,
                         .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                     "image"}}}),
        m_imageType(imageType) {}

  std::optional<VkImageType> getImageType() const { return m_imageType; }
  void setImageType(std::optional<VkImageType> imageType) {
    m_imageType = imageType;
  }

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "convert_resize_image"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  explicit ConvertResizeImage(std::optional<VkImageType> imageType)
      : m_imageType(imageType) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new ConvertResizeImage(m_imageType)};
  }
  std::optional<VkImageType> m_imageType;
};

class ConvertFormat : public Node {
public:
  ConvertFormat(Context &ctx)
      : Node(ctx,
             std::array{
                 Node::Use{
                     nullptr, &ctx.types().get<ImageTy>(),
                     new ImageUseInfo{
                         ImageAccessInfo{
                             .accessFlags = VK_ACCESS_MEMORY_READ_BIT,
                             .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                             .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                         "image"}},
                 Node::Use{nullptr, &ctx.types().get<FormatTy>(),
                           new BasicUseInfo{"format"}}},
             std::array{Node::Def{
                 &ctx.types().get<ImageTy>(),
                 new ImageDefInfo{
                     ImageAccessInfo{
                         .accessFlags = VK_ACCESS_MEMORY_WRITE_BIT,
                         .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                     "image"}}}) {}
  ConvertFormat(Context &ctx, Value &image, Value &format)
      : Node(ctx,
             std::array{
                 Node::Use{
                     &image,
                     new ImageUseInfo{
                         ImageAccessInfo{
                             .accessFlags = VK_ACCESS_MEMORY_READ_BIT,
                             .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                             .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                         "image"}},
                 Node::Use{&format, &ctx.types().get<FormatTy>(),
                           new BasicUseInfo{"format"}}},
             std::array{Node::Def{
                 &image.type(),
                 new ImageDefInfo{
                     ImageAccessInfo{
                         .accessFlags = VK_ACCESS_MEMORY_WRITE_BIT,
                         .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                     "image"}}}) {}

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "convert_format"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  ConvertFormat() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new ConvertFormat()};
  }
};

template <> class Clone<ImageTy> : public Node {
public:
  Clone(Context &ctx)
      : Node(ctx,
             std::array{
                 Node::Use{nullptr, &ctx.types().get<ImageTy>(),
                           new ImageUseInfo{ImageAccessInfo{}, "source"}}},
             std::array{
                 Node::Def{&ctx.types().get<ImageTy>(),
                           new ImageDefInfo{ImageAccessInfo{}, "clone"}}}) {}
  Clone(Context &ctx, Value &image)
      : Node(ctx,
             std::array{
                 Node::Use(&image, new ImageUseInfo{[]() {
                                                      ImageAccessInfo info{};
                                                      return info;
                                                    }(),
                                                    "source"})},
             std::array{Node::Def(&image.type(),
                                  new ImageDefInfo{[]() {
                                                     ImageAccessInfo info{};
                                                     return info;
                                                   }(),
                                                   "clone"})}) {}

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "clone"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  Clone() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new Clone()};
  }
};

template <> class Copy<ImageTy> : public Node {
public:
  Copy(Context &ctx)
      : Node(ctx,
             std::array{
                 Node::Use{
                     nullptr, &ctx.types().get<ImageTy>(),
                     new ImageUseInfo{
                         ImageAccessInfo{
                             .accessFlags = VK_ACCESS_MEMORY_READ_BIT,
                             .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                             .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                         "source"}},
                 Node::Use{
                     nullptr, &ctx.types().get<ImageTy>(),
                     new ImageUseInfo{
                         ImageAccessInfo{
                             .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                         0, "destination"}}},
             std::array{Node::Def(
                 &ctx.types().get<ImageTy>(),
                 new ImageDefInfo{
                     ImageAccessInfo{
                         .accessFlags = VK_ACCESS_MEMORY_WRITE_BIT,
                         .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                     1, "destination"})}) {}
  Copy(Context &ctx, Value &src, Value &dst)
      : Node(ctx,
             std::array{
                 Node::Use(&src,
                           new ImageUseInfo{
                               []() {
                                 ImageAccessInfo info{};
                                 info.layout =
                                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                 info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                                 info.accessFlags = VK_ACCESS_MEMORY_READ_BIT;
                                 info.stageFlags =
                                     VK_PIPELINE_STAGE_TRANSFER_BIT;
                                 return info;
                               }(),
                               "source"}),
                 Node::Use(
                     &dst,
                     new ImageUseInfo{
                         ImageAccessInfo{
                             .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                         0, "destination"})},
             std::array{Node::Def(
                 &dst.type(),
                 new ImageDefInfo{
                     ImageAccessInfo{
                         .accessFlags = VK_ACCESS_MEMORY_WRITE_BIT,
                         .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
                     1, "destination"})}) {}

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final;
  std::string_view name() const final { return "copy"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  Copy() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new Copy()};
  }
};

template <typename T> class Barrier {};

template <> class Barrier<ImageTy> : public Node {
public:
  Barrier(Context &ctx, VkImageLayout src, VkImageLayout dst)
      : Node(ctx,
             std::array{Node::Use{
                 nullptr, &ctx.types().get<ImageTy>(),
                 new ImageUseInfo{ImageAccessInfo{.layout = src}, 0, "image"}}},
             std::array{
                 Node::Def(&ctx.types().get<ImageTy>(),
                           new ImageDefInfo{ImageAccessInfo{.layout = dst}, 0,
                                            "image"})}) {}
  Barrier(Context &ctx, Value &image, VkImageLayout src, VkImageLayout dst)
      : Node(ctx,
             std::array{Node::Use(&image,
                                  [&]() {
                                    ImageAccessInfo info{};
                                    info.layout = src;
                                    info.accessFlags = 0;
                                    info.stageFlags = 0;
                                    auto ret =
                                        std::make_unique<ImageUseInfo>(info);
                                    ret->passthrough = 0;
                                    ret->setName("image");
                                    return ret.release();
                                  }())},
             std::array{Node::Def(&image.type(), [&]() {
               ImageAccessInfo info{};
               info.layout = dst;
               info.accessFlags = 0;
               info.stageFlags = 0;
               auto ret = std::make_unique<ImageDefInfo>(info);
               ret->passthrough = 0;
               ret->setName("image");
               return ret.release();
             }())}) {}

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "barrier"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;

private:
  Barrier() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new Barrier()};
  }
};

// Command nodes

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

/// @brief Scene is an interface consumed by render pass node. It must describe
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

  boost::container::small_vector<ImageAttachmentUseInfo, 2> attachments;
  boost::container::small_vector<DescriptorUseInfo, 2> descriptors;
  std::function<std::unique_ptr<MatScene>(const MaterializationEnvironment &,
                                          const MaterializationInfo &)>
      materialization;
};

class RenderPass : public Node {
public:
  RenderPass(Context &ctx, const Scene &scene)
      : Node(
            ctx,
            [&]() {
              const auto &imageType = ctx.types().get<ImageTy>();
              boost::container::small_vector<Node::Use, 4> uses;
              unsigned passIndex = 0;
              for (const auto &info : scene.attachments) {
                auto copyInfo = ownedClone(info);
                switch (copyInfo->kind) {
                case ImageAttachmentUseInfo::Kind::color:
                  copyInfo->setName("color attachment");
                  break;
                case ImageAttachmentUseInfo::Kind::depth:
                  copyInfo->setName("depth attachment");
                  break;
                case ImageAttachmentUseInfo::Kind::input:
                  copyInfo->setName("input attachment");
                  break;
                }
                if (copyInfo->kind != ImageAttachmentUseInfo::Kind::input)
                  copyInfo->passthrough = passIndex++;
                uses.emplace_back(nullptr, &imageType, std::move(copyInfo));
              }
              for (const auto &info : scene.descriptors) {
                auto copyInfo = ownedClone(info.useInfo());
                copyInfo->setName("descriptor");
                uses.emplace_back(nullptr, &imageType, std::move(copyInfo));
              }
              return uses;
            }(),
            [&]() {
              const auto &imageType = ctx.types().get<ImageTy>();
              boost::container::small_vector<Node::Def, 4> defs;
              unsigned passIndex = 0;
              for (const auto &info : scene.attachments) {
                if (info.kind != ImageAttachmentUseInfo::Kind::input) {
                  auto def = std::make_unique<ImageDefInfo>(info.defFromThis());
                  def->passthrough = passIndex;
                  def->setName(info.kind == ImageAttachmentUseInfo::Kind::color
                                   ? "color attachment"
                                   : "depth attachment");
                  defs.emplace_back(&imageType, std::move(def));
                }
                ++passIndex;
              }
              return defs;
            }()),
        m_scene(&scene), m_firstDescriptor(scene.attachments.size()) {}
  /// @brief create render pass node.
  /// @param ctx graph context handle.
  /// @param attachments array of image values. must match scene attachment
  /// layout.
  /// @param descriptors array of descripted values. must match scene attachment
  /// layout.
  /// @param scene a scene handle to render in this pass. it's layout must match
  /// attachments and descriptor values.
  RenderPass(Context &ctx, auto &&attachments, auto &&descriptors,
             const Scene &scene)
      : Node(
            ctx,
            [&]() {
              auto &attachmentLayout = scene.attachments;
              if (attachmentLayout.size() != std::ranges::size(attachments))
                throw std::runtime_error(
                    "scene has incompatible number of attachments");
              boost::container::small_vector<Node::Use, 4> uses;
              unsigned passIndex = 0;
              for (auto &&[val, info] :
                   std::views::zip(attachments, attachmentLayout)) {
                auto copyInfo = ownedClone(info);
                switch (copyInfo->kind) {
                case ImageAttachmentUseInfo::Kind::color:
                  copyInfo->setName("color attachment");
                  break;
                case ImageAttachmentUseInfo::Kind::depth:
                  copyInfo->setName("depth attachment");
                  break;
                case ImageAttachmentUseInfo::Kind::input:
                  copyInfo->setName("input attachment");
                  break;
                }
                if (copyInfo->kind != ImageAttachmentUseInfo::Kind::input) {
                  copyInfo->passthrough = passIndex++;
                }
                uses.emplace_back(val, std::move(copyInfo));
              }
              auto &descriptorLayout = scene.descriptors;
              if (descriptorLayout.size() != std::ranges::size(descriptors))
                throw std::runtime_error(
                    "scene has incompatible number of descriptors");
              for (auto &&[val, info] :
                   std::views::zip(descriptors, descriptorLayout)) {
                auto copyInfo = ownedClone(info.useInfo());
                copyInfo->setName("descriptor");
                uses.emplace_back(val, std::move(copyInfo));
              }

              return uses;
            }(),
            [&]() {
              auto &attachmentLayout = scene.attachments;
              if (attachmentLayout.size() != std::ranges::size(attachments))
                throw std::runtime_error(
                    "scene has incompatible number of attachments");
              boost::container::small_vector<Node::Def, 4> defs;
              unsigned passIndex = 0;
              for (auto &&[val, info] :
                   std::views::zip(attachments, attachmentLayout)) {
                if (info.kind != ImageAttachmentUseInfo::Kind::input) {
                  auto def = std::make_unique<ImageDefInfo>(info.defFromThis());
                  def->passthrough = passIndex;
                  def->setName(info.kind == ImageAttachmentUseInfo::Kind::color
                                   ? "color attachment"
                                   : "depth attachment");
                  defs.emplace_back(&val->type(), std::move(def));
                }
                passIndex++;
              }
              return defs;
            }()),
        m_scene(&scene), m_firstDescriptor(std::ranges::size(attachments)) {}
  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final;
  std::string_view name() const final { return "render_pass"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;
  const Scene &scene() const { return *m_scene; }
  bool acceptsScene(const Scene &scene) const;
  bool setScene(const Scene &scene);

private:
  const Scene *m_scene;
  unsigned m_firstDescriptor;
  RenderPass(const Scene &scene, unsigned firstDescriptor)
      : m_scene(&scene), m_firstDescriptor(firstDescriptor) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new RenderPass(*m_scene, m_firstDescriptor)};
  }
};

/// @brief Materialized compute context. Implementations bind compute pipelines,
/// descriptor sets, and record kernel dispatches for a ComputePass.
class MatComputeContext {
public:
  virtual void onCompute(vkw::ComputePassRecorder &commands,
                         const Frame &frame) = 0;
  virtual ~MatComputeContext() = default;
};

/// @brief ComputeContext is an interface consumed by ComputePass. It describes
/// the pass descriptor layout and creates the object that records its kernel
/// invocations. Passthrough descriptors become ComputePass results.
struct ComputeContext final {
  using MaterializedDescriptor = Scene::MaterializedDescriptor;

  struct MaterializationInfo {
    boost::container::small_vector<MaterializedDescriptor, 2> descriptors;
  };

  boost::container::small_vector<DescriptorUseInfo, 2> descriptors;
  std::function<std::unique_ptr<MatComputeContext>(
      const MaterializationEnvironment &, const MaterializationInfo &)>
      materialization;
};

class ComputePass : public Node {
public:
  ComputePass(Context &ctx, const ComputeContext &computeContext)
      : Node(
            ctx,
            [&]() {
              const auto &imageType = ctx.types().get<ImageTy>();
              boost::container::small_vector<Node::Use, 4> uses;
              unsigned resultIndex = 0;
              for (const auto &descriptor : computeContext.descriptors) {
                auto copyInfo = ownedClone(descriptor.useInfo());
                copyInfo->setName("descriptor");
                auto *imageInfo =
                    dyn_cast<ImageDescriptorUseInfo>(copyInfo.get());
                if (!imageInfo) {
                  throw std::runtime_error(
                      "compute context has an unsupported descriptor type");
                }
                imageInfo->setShaderStages(VK_SHADER_STAGE_COMPUTE_BIT);
                if (descriptor.isPassthrough()) {
                  if (imageInfo->type() != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    throw std::runtime_error(
                        "only storage image descriptors can be passthrough");
                  imageInfo->access.accessFlags |= VK_ACCESS_SHADER_WRITE_BIT;
                  imageInfo->passthrough = resultIndex++;
                }
                uses.emplace_back(nullptr, &imageType, std::move(copyInfo));
              }
              return uses;
            }(),
            [&]() {
              const auto &imageType = ctx.types().get<ImageTy>();
              boost::container::small_vector<Node::Def, 4> defs;
              unsigned useIndex = 0;
              for (const auto &descriptor : computeContext.descriptors) {
                if (descriptor.isPassthrough()) {
                  const auto *imageInfo =
                      dyn_cast<ImageDescriptorUseInfo>(&descriptor.useInfo());
                  if (!imageInfo)
                    throw std::runtime_error(
                        "compute context has an unsupported passthrough "
                        "descriptor type");
                  if (imageInfo->type() != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    throw std::runtime_error(
                        "only storage image descriptors can be passthrough");
                  auto access = imageInfo->access;
                  access.stageFlags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                  access.accessFlags = VK_ACCESS_SHADER_WRITE_BIT;
                  auto def = std::make_unique<ImageDefInfo>(access, useIndex,
                                                            "descriptor");
                  defs.emplace_back(&imageType, std::move(def));
                }
                ++useIndex;
              }
              return defs;
            }()),
        m_computeContext(&computeContext) {}

  ComputePass(Context &ctx, auto &&descriptors,
              const ComputeContext &computeContext)
      : Node(
            ctx,
            [&]() {
              if (computeContext.descriptors.size() !=
                  std::ranges::size(descriptors))
                throw std::runtime_error(
                    "compute context has incompatible number of descriptors");
              boost::container::small_vector<Node::Use, 4> uses;
              unsigned resultIndex = 0;
              for (auto &&[value, descriptor] :
                   std::views::zip(descriptors, computeContext.descriptors)) {
                auto copyInfo = ownedClone(descriptor.useInfo());
                copyInfo->setName("descriptor");
                auto *imageInfo =
                    dyn_cast<ImageDescriptorUseInfo>(copyInfo.get());
                if (!imageInfo) {
                  throw std::runtime_error(
                      "compute context has an unsupported descriptor type");
                }
                imageInfo->setShaderStages(VK_SHADER_STAGE_COMPUTE_BIT);
                if (descriptor.isPassthrough()) {
                  if (imageInfo->type() != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    throw std::runtime_error(
                        "only storage image descriptors can be passthrough");
                  imageInfo->access.accessFlags |= VK_ACCESS_SHADER_WRITE_BIT;
                  imageInfo->passthrough = resultIndex++;
                }
                uses.emplace_back(value, std::move(copyInfo));
              }
              return uses;
            }(),
            [&]() {
              if (computeContext.descriptors.size() !=
                  std::ranges::size(descriptors))
                throw std::runtime_error(
                    "compute context has incompatible number of descriptors");
              boost::container::small_vector<Node::Def, 4> defs;
              unsigned useIndex = 0;
              for (auto &&[value, descriptor] :
                   std::views::zip(descriptors, computeContext.descriptors)) {
                if (descriptor.isPassthrough()) {
                  const auto *imageInfo =
                      dyn_cast<ImageDescriptorUseInfo>(&descriptor.useInfo());
                  if (!imageInfo)
                    throw std::runtime_error(
                        "compute context has an unsupported passthrough "
                        "descriptor type");
                  if (imageInfo->type() != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    throw std::runtime_error(
                        "only storage image descriptors can be passthrough");
                  auto access = imageInfo->access;
                  access.stageFlags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                  access.accessFlags = VK_ACCESS_SHADER_WRITE_BIT;
                  auto def = std::make_unique<ImageDefInfo>(access, useIndex,
                                                            "descriptor");
                  defs.emplace_back(&value->type(), std::move(def));
                }
                ++useIndex;
              }
              return defs;
            }()),
        m_computeContext(&computeContext) {}

  const AttributesBase *
  getAttributes(Context &ctx, const Value &result,
                std::span<const AttributesBase *> useAttributes) const override;
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final;
  std::string_view name() const final { return "compute_pass"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return false; }
  bool materialize(MaterializationContext &ctx) final;
  const ComputeContext &computeContext() const { return *m_computeContext; }
  bool acceptsComputeContext(const ComputeContext &computeContext) const;
  bool setComputeContext(const ComputeContext &computeContext);

private:
  const ComputeContext *m_computeContext;
  explicit ComputePass(const ComputeContext &computeContext)
      : m_computeContext(&computeContext) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new ComputePass(*m_computeContext)};
  }
};

// Terminator nodes

class Present : public Node {
public:
  Present(Context &ctx)
      : Node(ctx,
             std::array{Node::Use{nullptr, &ctx.types().get<ImageTy>(),
                                  makeImageUseInfo()}},
             Node::EmptyResults) {}
  Present(Context &ctx, Value &image)
      : Node(ctx, std::array{Node::Use{&image, makeImageUseInfo()}},
             Node::EmptyResults) {}
  const AttributesBase *getAttributes(
      Context &ctx, const Value &result,
      std::span<const AttributesBase *> useAttributes) const override {
    return nullptr;
  }
  std::optional<VerifyError> verify(Context &ctx,
                                    const AttributesAnalysis &aa) const final {
    return std::nullopt;
  }
  std::string_view name() const final { return "present_image"; }
  void dumpAttributes(std::ostream &os) const final {}
  bool hasVisibleSideEffects() const final { return true; }
  bool materialize(MaterializationContext &ctx) final;

private:
  static ImageUseInfo *makeImageUseInfo() {
    auto *info = new ImageUseInfo{
        ImageAccessInfo{.accessFlags = 0,
                        .stageFlags = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                        .layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR},
        "image"};
    using Channel = FormatConstraintInfo::Channel;
    using NumericFormat = FormatConstraintInfo::NumericFormat;
    info->formatConstraint.addChannelConstraint(Channel::R, 8,
                                                NumericFormat::UNORM);
    info->formatConstraint.addChannelConstraint(Channel::G, 8,
                                                NumericFormat::UNORM);
    info->formatConstraint.addChannelConstraint(Channel::B, 8,
                                                NumericFormat::UNORM);
    info->formatConstraint.addChannelConstraint(Channel::A, 8,
                                                NumericFormat::UNORM);
    info->formatConstraint.addChannelConstraint(Channel::D, 0);
    info->formatConstraint.addChannelConstraint(Channel::S, 0);
    info->viewTypeConstraint = VK_IMAGE_VIEW_TYPE_2D;
    return info;
  }
  Present() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new Present()};
  }
};

} // namespace imvk::graph