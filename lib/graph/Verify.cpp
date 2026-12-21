#include "imvk/graph/Attributes.hpp"
#include "imvk/graph/ImageSupport.hpp"
#include "imvk/graph/Nodes.hpp"
#include <limits>

#include <memory>
#include <unordered_set>

namespace imvk::graph {

namespace {

template <std::derived_from<VerifyErrorBase> Error>
VerifyError makeVerifyError(Node *node = nullptr, Use *use = nullptr,
                            Value *value = nullptr) {
  return VerifyError{{node, use, value}, std::make_unique<Error>()};
}

std::optional<VerifyError> constraintError(const Node &node,
                                           std::string message) {
  return VerifyError{{const_cast<Node *>(&node), nullptr, nullptr},
                     std::make_unique<NodeConstraintError>(std::move(message))};
}

std::optional<VerifyError>
validateImageAttributes(const Node &node, const Attributes<ImageTy> &image) {
  auto layers = image.layers.getConstant(), levels = image.levels.getConstant();
  if ((layers &&
       (!*layers || *layers > std::numeric_limits<uint32_t>::max())) ||
      (levels && (!*levels || *levels > std::numeric_limits<uint32_t>::max())))
    return constraintError(
        node, "image layer and mip counts must be positive uint32 values");
  if (auto format = image.format.getConstant();
      format && !supportedImageFormat(*format))
    return constraintError(node, "unsupported image format/aspects");
  if (auto extent = image.extents.getConstant()) {
    VkImageCreateInfo info{};
    info.extent = *extent;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.imageType =
        image.imageType.getConstant().value_or(imageTypeForExtents(*extent));
    info.format = image.format.getConstant().value_or(VK_FORMAT_R8_UNORM);
    info.arrayLayers = layers.value_or(1);
    info.mipLevels = levels.value_or(1);
    if (auto reason = invalidImageParameters(info))
      return constraintError(node, std::string(*reason));
  }
  return std::nullopt;
}

bool hasExpectedOperandTypes(const Node &node) {
  auto typeIs = [&](size_t i, const auto *tag) {
    using Ty = std::remove_pointer_t<decltype(tag)>;
    return i < node.uses().size() && isa<Ty>(node.uses()[i].typeOrNull());
  };
  if (isa<MakeImage>(&node))
    return node.uses().size() == 4 && typeIs(0, (ExtentsTy *)nullptr) &&
           typeIs(1, (FormatTy *)nullptr) &&
           typeIs(2, (IntegerScalarTy *)nullptr) &&
           typeIs(3, (IntegerScalarTy *)nullptr);
  if (isa<Copy<ImageTy>>(&node))
    return node.uses().size() == 2 && typeIs(0, (ImageTy *)nullptr) &&
           typeIs(1, (ImageTy *)nullptr);
  if (isa<ResizeImage>(&node))
    return node.uses().size() == 2 && typeIs(0, (ImageTy *)nullptr) &&
           typeIs(1, (ExtentsTy *)nullptr);
  if (isa<ConvertFormat>(&node))
    return node.uses().size() == 2 && typeIs(0, (ImageTy *)nullptr) &&
           typeIs(1, (FormatTy *)nullptr);
  if (isa<ConvertResizeImage>(&node))
    return node.uses().size() == 3 && typeIs(0, (ImageTy *)nullptr) &&
           typeIs(1, (ExtentsTy *)nullptr) && typeIs(2, (FormatTy *)nullptr);
  if (isa<HalfExtents>(&node))
    return node.uses().size() == 1 && typeIs(0, (ExtentsTy *)nullptr);
  if (isa<GetExtents>(&node) || isa<Clone<ImageTy>>(&node) ||
      isa<Barrier<ImageTy>>(&node) || isa<AssumeCompatibleFormat>(&node) ||
      isa<AssumeCompatibleExtents>(&node) || isa<Present>(&node))
    return node.uses().size() == 1 && typeIs(0, (ImageTy *)nullptr);
  if (isa<RenderPass>(&node) || isa<ComputePass>(&node))
    return std::ranges::all_of(node.uses(), [](const auto &use) {
      return isa<ImageTy>(use.typeOrNull());
    });
  return true;
}

} // namespace

std::optional<VerifyError> verifyWorkflow(const Workflow &wf) {
  // AttributesAnalysis and Node::verify currently require mutable handles even
  // though verification does not mutate the workflow's graph structure.
  auto &workflow = const_cast<Workflow &>(wf);

  std::unordered_set<const Node *> precedingNodes;
  for (auto &node : workflow) {
    if (!hasExpectedOperandTypes(node))
      return constraintError(node,
                             "node operand types do not match its schema");
    for (const auto &result : node.results())
      if (!result.typeOrNull())
        return constraintError(node, "result has no type");
    for (auto &use : node.uses()) {
      if (!use.hasValue())
        return makeVerifyError<MissingUseValueError>(&node, &use);

      auto &value = use.value();
      if (value.isNull())
        return makeVerifyError<MissingUseValueError>(&node, &use, &value);

      if (!precedingNodes.contains(&value.node()))
        return makeVerifyError<InvalidTopologyError>(&node, &use, &value);

      if (!use.typeOrNull() || !value.typeOrNull() ||
          &use.type() != &value.type())
        return makeVerifyError<UseTypeMismatchError>(&node, &use, &value);
    }
    precedingNodes.insert(&node);
  }

  for (auto &node : workflow) {
    if (auto *dynamic = dyn_cast<Dynamic<IntegerScalarTy>>(&node);
        dynamic && !dynamic->producer)
      return constraintError(node, "dynamic integer has no producer callback");
    if (auto *dynamic = dyn_cast<Dynamic<FormatTy>>(&node);
        dynamic && !dynamic->producer)
      return constraintError(node, "dynamic format has no producer callback");
  }
  AttributesAnalysis attributes{workflow};
  for (auto &node : workflow) {
    for (const auto &result : node.results()) {
      if (!isa<ImageTy>(result.typeOrNull()))
        continue;
      if (auto error = validateImageAttributes(
              node, attributes.getAttributesFor<Attributes<ImageTy>>(result)))
        return error;
    }
    for (const auto &use : node.uses()) {
      const auto *info = dyn_cast<ImageUseInfo>(use.info());
      if (info && info->viewTypeConstraint &&
          !imageTypeForViewType(*info->viewTypeConstraint))
        return constraintError(
            node, "unsupported image view type (cube views are unavailable)");
    }
    if (auto error = node.verify(workflow.context(), attributes))
      return error;
  }

  Present *present = nullptr;
  for (auto &node : workflow) {
    if (auto *currentPresent = dyn_cast<Present>(&node)) {
      if (present)
        return makeVerifyError<MultiplePresentImageError>(currentPresent);
      present = currentPresent;
    }
  }

  return std::nullopt;
}

std::optional<VerifyError>
RenderPass::verify(Context &ctx, const AttributesAnalysis &aa) const {
  if (!scene().materialization)
    return constraintError(*this,
                           "render pass has no materialization callback");
  if (scene().attachments.empty())
    return constraintError(*this,
                           "render pass requires at least one attachment");
  return std::nullopt;
}

std::optional<VerifyError>
ComputePass::verify(Context &ctx, const AttributesAnalysis &aa) const {
  if (!computeContext().materialization)
    return constraintError(*this,
                           "compute pass has no materialization callback");
  return std::nullopt;
}

std::optional<VerifyError>
Copy<ImageTy>::verify(Context &ctx, const AttributesAnalysis &aa) const {
  const auto &source =
      aa.getAttributesFor<Attributes<ImageTy>>(uses()[0].value());
  const auto &destination =
      aa.getAttributesFor<Attributes<ImageTy>>(uses()[1].value());
  auto differs = [](const auto &a, const auto &b) {
    return a.getConstant() && b.getConstant() &&
           a.getConstant() != b.getConstant();
  };
  if (differs(source.extents, destination.extents) ||
      differs(source.format, destination.format) ||
      differs(source.imageType, destination.imageType) ||
      differs(source.layers, destination.layers) ||
      differs(source.levels, destination.levels))
    return constraintError(*this, "image copy requires matching extents, "
                                  "formats, dimensionality, layers and mips");
  return std::nullopt;
}

std::optional<VerifyError>
MakeImage::verify(Context &ctx, const AttributesAnalysis &aa) const {
  return validateImageAttributes(
      *this, aa.getAttributesFor<Attributes<ImageTy>>(results().front()));
}

} // namespace imvk::graph
