#include "imvk/graph/Passes.hpp"

#include "imvk/graph/Attributes.hpp"
#include "imvk/graph/ImageSupport.hpp"
#include "imvk/graph/Nodes.hpp"
#include "imvk/graph/Types.hpp"

#include <boost/container/small_vector.hpp>
#include <stdexcept>
#include <vulkan/vulkan_format_traits.hpp>

namespace imvk::graph {

namespace {

bool canBeConversionTarget(vk::Format format) {
  if (format == vk::Format::eUndefined || vk::isCompressed(format) ||
      vk::planeCount(format) != 1)
    return false;
  const auto blockExtent = vk::blockExtent(format);
  return blockExtent == std::array<uint8_t, 3>{1, 1, 1};
}

const std::vector<VkFormat> &conversionTargetFormats() {
  static const auto formats = [] {
    std::vector<VkFormat> result;
    for (const auto format : vk::getAllFormats()) {
      if (canBeConversionTarget(format))
        result.push_back(static_cast<VkFormat>(format));
    }
    return result;
  }();
  return formats;
}

struct ConstrainedUse {
  Use *use;
  const FormatConstraintInfo *constraint;
};

struct TypeConstrainedUse {
  Use *use;
  VkImageViewType constraint;
};

std::optional<VkFormat>
selectFormat(std::span<const ConstrainedUse> constrainedUses,
             std::optional<VkFormat> sourceFormat) {
  std::optional<VkFormat> selected;
  size_t selectedCoverage = 0;
  for (const auto format : conversionTargetFormats()) {
    if (sourceFormat && !blitFormatsCompatible(*sourceFormat, format))
      continue;
    const auto coverage =
        std::ranges::count_if(constrainedUses, [&](const auto &constrainedUse) {
          return constrainedUse.constraint->isCompatible(format);
        });
    if (coverage > selectedCoverage) {
      selected = format;
      selectedCoverage = coverage;
    }
  }
  return selected;
}

std::optional<
    std::pair<Value *, boost::container::small_vector<ConstrainedUse, 4>>>
findConversionsToInsert(Workflow &workflow,
                        const AttributesAnalysis &attributes) {
  auto hasAssumedCompatibleFormat = [](const Value &value) {
    const Value *current = &value;
    while (true) {
      if (isa<AssumeCompatibleFormat>(&current->node()))
        return true;
      if (!isa<AssumeCompatibleExtents>(&current->node()))
        return false;
      current = &current->node().uses().front().value();
    }
  };
  for (auto &node : workflow) {
    for (auto &value : node.results()) {
      if (!isa<ImageTy>(&value.type()))
        continue;
      if (hasAssumedCompatibleFormat(value))
        continue;

      const auto sourceFormat =
          attributes.getAttributesFor<Attributes<ImageTy>>(value)
              .format.getConstant();
      boost::container::small_vector<ConstrainedUse, 4> incompatibleUses;
      for (auto &use : value.users()) {
        if (isa<ConvertFormat>(&use.user()) ||
            isa<ConvertResizeImage>(&use.user()))
          continue;
        const auto *info = dyn_cast<const ImageUseInfo>(use.info());
        if (!info || info->formatConstraint.empty())
          continue;
        if (sourceFormat && info->formatConstraint.isCompatible(*sourceFormat))
          continue;
        incompatibleUses.push_back({&use, &info->formatConstraint});
      }
      if (!incompatibleUses.empty())
        return std::pair{&value, std::move(incompatibleUses)};
    }
  }
  return std::nullopt;
}

std::optional<
    std::pair<Value *, boost::container::small_vector<TypeConstrainedUse, 4>>>
findTypeConversionsToInsert(Workflow &workflow,
                            const AttributesAnalysis &attributes) {
  auto hasAssumedCompatibleExtents = [](const Value &value) {
    const Value *current = &value;
    while (true) {
      if (isa<AssumeCompatibleExtents>(&current->node()))
        return true;
      if (!isa<AssumeCompatibleFormat>(&current->node()) &&
          !isa<ConvertFormat>(&current->node()))
        return false;
      current = &current->node().uses().front().value();
    }
  };
  for (auto &node : workflow) {
    for (auto &value : node.results()) {
      if (!isa<ImageTy>(&value.type()))
        continue;
      if (hasAssumedCompatibleExtents(value))
        continue;

      const auto &sourceAttributes =
          attributes.getAttributesFor<Attributes<ImageTy>>(value);
      const auto sourceType = sourceAttributes.imageType.getConstant();
      boost::container::small_vector<TypeConstrainedUse, 4> incompatibleUses;
      for (auto &use : value.users()) {
        const auto *info = dyn_cast<const ImageUseInfo>(use.info());
        if (!info || !info->viewTypeConstraint)
          continue;
        const auto requiredType =
            imageTypeForViewType(*info->viewTypeConstraint);
        if (!requiredType)
          throw std::runtime_error(
              "unsupported Vulkan image view type constraint "
              "on image use '" +
              std::string(info->name()) + "'");
        if (const auto layers = sourceAttributes.layers.getConstant();
            layers &&
            !imageViewTypeAcceptsLayers(*info->viewTypeConstraint, *layers))
          throw std::runtime_error(
              "image layer count cannot satisfy the Vulkan image view type "
              "constraint of image use '" +
              std::string(info->name()) + "'");
        if (sourceType == requiredType)
          continue;
        incompatibleUses.push_back({&use, *info->viewTypeConstraint});
      }
      if (!incompatibleUses.empty())
        return std::pair{&value, std::move(incompatibleUses)};
    }
  }
  return std::nullopt;
}

} // namespace

bool InsertFormatConversionsPass::run(Workflow &workflow) const {
  bool changed = false;
  while (true) {
    const AttributesAnalysis attributes{workflow};
    auto pending = findConversionsToInsert(workflow, attributes);
    if (!pending)
      return changed;

    auto &[source, incompatibleUses] = *pending;
    const auto selectedFormat =
        selectFormat(incompatibleUses,
                     attributes.getAttributesFor<Attributes<ImageTy>>(*source)
                         .format.getConstant());
    if (!selectedFormat)
      throw std::runtime_error(
          "no executable Vulkan blit format satisfies the format "
          "constraint of image use '" +
          std::string(incompatibleUses.front().use->info()->name()) + "'");

    auto insertionPoint = std::next(workflow.iteratorTo(&source->node()));
    WorkflowBuilder builder{workflow, insertionPoint};
    auto &format =
        builder.create<Constant<FormatTy>>(*selectedFormat)->results().front();
    auto &converted =
        builder.create<ConvertFormat>(*source, format)->results().front();

    for (const auto &[use, constraint] : incompatibleUses) {
      if (constraint->isCompatible(*selectedFormat))
        use->replaceBy(&converted);
    }
    changed = true;
  }
}

bool InsertImageTypeConversionsPass::run(Workflow &workflow) const {
  bool changed = false;
  while (true) {
    const AttributesAnalysis attributes{workflow};
    auto pending = findTypeConversionsToInsert(workflow, attributes);
    if (!pending)
      return changed;

    auto &[source, incompatibleUses] = *pending;
    const auto selectedType =
        *imageTypeForViewType(incompatibleUses.front().constraint);
    auto insertionPoint = std::next(workflow.iteratorTo(&source->node()));
    WorkflowBuilder builder{workflow, insertionPoint};
    auto &extents = builder.create<GetExtents>(*source)->results().front();
    auto &converted =
        builder.create<ResizeImage>(*source, extents, selectedType)
            ->results()
            .front();

    for (const auto &[use, constraint] : incompatibleUses) {
      if (imageTypeForViewType(constraint) == selectedType)
        use->replaceBy(&converted);
    }
    changed = true;
  }
}

namespace {

bool foldImageConversionIntoMakeImage(Workflow &workflow) {
  const AttributesAnalysis attributes{workflow};
  for (auto &node : workflow) {
    Value *source = nullptr;
    Value *targetExtents = nullptr;
    Value *targetFormat = nullptr;
    std::optional<VkImageType> explicitImageType;

    if (auto *convert = dyn_cast<ConvertFormat>(&node)) {
      source = &convert->uses()[0].value();
      targetFormat = &convert->uses()[1].value();
    } else if (auto *resize = dyn_cast<ResizeImage>(&node)) {
      source = &resize->uses()[0].value();
      targetExtents = &resize->uses()[1].value();
      explicitImageType = resize->getImageType();
    } else if (auto *convertResize = dyn_cast<ConvertResizeImage>(&node)) {
      source = &convertResize->uses()[0].value();
      targetExtents = &convertResize->uses()[1].value();
      targetFormat = &convertResize->uses()[2].value();
      explicitImageType = convertResize->getImageType();
    } else {
      continue;
    }

    auto *makeImage = dyn_cast<MakeImage>(&source->node());
    if (!makeImage)
      continue;
    if (!targetExtents)
      targetExtents = &makeImage->uses()[0].value();
    if (!targetFormat)
      targetFormat = &makeImage->uses()[1].value();
    if (explicitImageType &&
        attributes.getAttributesFor<Attributes<ExtentsTy>>(*targetExtents)
                .imageType.getConstant() != explicitImageType)
      continue;

    auto *getExtents = dyn_cast<GetExtents>(&targetExtents->node());
    if (getExtents &&
        &getExtents->uses()[0].value() == &makeImage->results().front())
      targetExtents = &makeImage->uses()[0].value();

    WorkflowBuilder builder{workflow, node};
    auto &replacement = builder
                            .create<MakeImage>(*targetExtents, *targetFormat,
                                               makeImage->uses()[2].value(),
                                               makeImage->uses()[3].value())
                            ->results()
                            .front();
    node.results().front().replaceAllUsesWith(&replacement);
    workflow.erase(&node);

    if (getExtents && std::ranges::empty(getExtents->results().front().users()))
      workflow.erase(getExtents);
    if (std::ranges::empty(makeImage->results().front().users()))
      workflow.erase(makeImage);
    return true;
  }
  return false;
}

bool combineResizeAndFormatConversion(Workflow &workflow) {
  ResizeImage *resize = nullptr;
  ConvertFormat *convert = nullptr;
  bool resizeFirst = false;

  for (auto &node : workflow) {
    auto *candidateResize = dyn_cast<ResizeImage>(&node);
    if (!candidateResize)
      continue;

    auto &resizeInput = candidateResize->uses()[0].value();
    if (auto *candidateConvert = dyn_cast<ConvertFormat>(&resizeInput.node())) {
      const auto canFuse = std::ranges::all_of(
          candidateConvert->results().front().users(), [&](const Use &use) {
            if (&use == &candidateResize->uses()[0])
              return true;
            auto *getExtents = dyn_cast<GetExtents>(&use.user());
            return getExtents && &getExtents->results().front() ==
                                     &candidateResize->uses()[1].value();
          });
      if (!canFuse)
        continue;
      resize = candidateResize;
      convert = candidateConvert;
      break;
    }

    auto users = candidateResize->results().front().users();
    if (std::ranges::distance(users) != 1)
      continue;
    auto *candidateConvert = dyn_cast<ConvertFormat>(&users.begin()->user());
    if (!candidateConvert)
      continue;
    resize = candidateResize;
    convert = candidateConvert;
    resizeFirst = true;
    break;
  }

  if (!resize || !convert)
    return false;

  auto &source =
      resizeFirst ? resize->uses()[0].value() : convert->uses()[0].value();
  auto &extents = resize->uses()[1].value();
  auto &format = convert->uses()[1].value();

  if (!resizeFirst && isa<GetExtents>(&extents.node()) &&
      &extents.node().uses()[0].value() == &convert->results().front())
    extents.node().uses()[0].replaceBy(&source);

  Node *second =
      resizeFirst ? static_cast<Node *>(convert) : static_cast<Node *>(resize);
  WorkflowBuilder builder{workflow, *second};
  auto &combined = builder
                       .create<ConvertResizeImage>(source, extents, format,
                                                   resize->getImageType())
                       ->results()
                       .front();
  second->results().front().replaceAllUsesWith(&combined);

  Node *first =
      resizeFirst ? static_cast<Node *>(resize) : static_cast<Node *>(convert);
  workflow.erase(second);
  assert(std::ranges::empty(first->results().front().users()));
  workflow.erase(first);
  return true;
}

} // namespace

bool CombineImageConversionsPass::run(Workflow &workflow) const {
  bool changed = false;
  while (foldImageConversionIntoMakeImage(workflow) ||
         combineResizeAndFormatConversion(workflow))
    changed = true;
  return changed;
}

bool RemoveAssumeCompatibleFormatsPass::run(Workflow &workflow) const {
  boost::container::small_vector<AssumeCompatibleFormat *, 4> assumptions;
  for (auto &node : workflow) {
    if (auto *assumption = dyn_cast<AssumeCompatibleFormat>(&node))
      assumptions.push_back(assumption);
  }

  for (auto *assumption : assumptions) {
    assert(assumption->uses().size() == 1);
    assert(assumption->results().size() == 1);
    auto &input = assumption->uses().front().value();
    assumption->results().front().replaceAllUsesWith(&input);
    workflow.erase(assumption);
  }
  return !assumptions.empty();
}

bool RemoveAssumeCompatibleExtentsPass::run(Workflow &workflow) const {
  boost::container::small_vector<AssumeCompatibleExtents *, 4> assumptions;
  for (auto &node : workflow) {
    if (auto *assumption = dyn_cast<AssumeCompatibleExtents>(&node))
      assumptions.push_back(assumption);
  }

  for (auto *assumption : assumptions) {
    assert(assumption->uses().size() == 1);
    assert(assumption->results().size() == 1);
    auto &input = assumption->uses().front().value();
    assumption->results().front().replaceAllUsesWith(&input);
    workflow.erase(assumption);
  }
  return !assumptions.empty();
}

} // namespace imvk::graph
