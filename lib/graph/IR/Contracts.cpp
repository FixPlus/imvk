#include "imvk/graph/IR/Contracts.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include <algorithm>
#include <limits>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/ADT/TypeSwitch.h>
#include <mlir/IR/Builders.h>
#include <vulkan/vulkan_core.h>

namespace imvk::ir {
bool bindingWrites(const BindingContract &binding) {
  return std::visit(
      [](const auto &value) {
        if constexpr (std::is_same_v<std::decay_t<decltype(value)>,
                                     AttachmentContract>)
          return value.role != AttachmentRole::input;
        else
          return value.writable;
      },
      binding);
}
const FormatConstraint &bindingFormat(const BindingContract &binding) {
  return std::visit(
      [](const auto &value) -> const FormatConstraint & {
        return value.format;
      },
      binding);
}
ViewType bindingView(const BindingContract &binding) {
  return std::visit([](const auto &value) { return value.view; }, binding);
}
const ImageAccess &bindingUse(const BindingContract &binding) {
  return std::visit(
      [](const auto &value) -> const ImageAccess & { return value.use; },
      binding);
}
const ImageAccess &bindingDefinition(const BindingContract &binding) {
  return std::visit(
      [](const auto &value) -> const ImageAccess & { return value.definition; },
      binding);
}
llvm::StringRef workloadKindName(WorkloadKind kind) {
  switch (kind) {
  case WorkloadKind::host:
    return "host";
  case WorkloadKind::render:
    return "render";
  case WorkloadKind::compute:
    return "compute";
  case WorkloadKind::command:
    return "command";
  }
  return {};
}
std::optional<WorkloadKind> parseWorkloadKind(llvm::StringRef name) {
  return llvm::StringSwitch<std::optional<WorkloadKind>>(name)
      .Case("host", WorkloadKind::host)
      .Case("render", WorkloadKind::render)
      .Case("compute", WorkloadKind::compute)
      .Case("command", WorkloadKind::command)
      .Default(std::nullopt);
}

std::optional<std::string> invalidContract(const WorkloadContract &contract) {
  if (workloadKindName(contract.kind).empty())
    return "unknown workload kind";
  if (contract.kind == WorkloadKind::host) {
    if (!contract.bindings.empty() || !contract.resultBindings.empty())
      return "host workloads cannot declare image bindings";
    for (const auto *types : {&contract.hostInputs, &contract.hostResults})
      for (auto type : *types)
        if (type != HostValueKind::integer && type != HostValueKind::format &&
            type != HostValueKind::imageKind && type != HostValueKind::extent &&
            !(types == &contract.hostInputs && type == HostValueKind::readback))
          return "unsupported host value type";
    return std::nullopt;
  }
  if (!contract.hostResults.empty())
    return "image workloads cannot declare host results";
  for (auto type : contract.hostInputs)
    if (type != HostValueKind::integer && type != HostValueKind::format &&
        type != HostValueKind::imageKind && type != HostValueKind::extent)
      return "image workload parameters require scalar host values";
  if (contract.bindings.size() >
      static_cast<size_t>(std::numeric_limits<int32_t>::max()))
    return "too many workload bindings";
  bool descriptors = false, attachment = false;
  for (const auto &binding : contract.bindings) {
    if (auto *value = std::get_if<AttachmentContract>(&binding)) {
      if (contract.kind != WorkloadKind::render || descriptors)
        return "render attachments must precede descriptors";
      if (!symbolizeAttachmentRole(static_cast<uint32_t>(value->role)) ||
          !symbolizeLoadOp(static_cast<uint32_t>(value->load)) ||
          !symbolizeStoreOp(static_cast<uint32_t>(value->store)))
        return "invalid attachment role or load/store operation";
      attachment = true;
    } else if (auto *value = std::get_if<DescriptorContract>(&binding)) {
      if (contract.kind != WorkloadKind::render &&
          contract.kind != WorkloadKind::compute)
        return "only render/compute workloads accept descriptors";
      descriptors = true;
      if (!symbolizeDescriptorKind(static_cast<uint32_t>(value->kind)) ||
          !value->stages ||
          (value->writable && value->kind != DescriptorKind::storageImage))
        return "invalid descriptor kind, stages or write contract";
      if (contract.kind == WorkloadKind::compute &&
          value->stages != VK_SHADER_STAGE_COMPUTE_BIT)
        return "compute descriptors require compute shader stages";
      auto layout = value->use.layout;
      bool sampledLayout =
          layout == VK_IMAGE_LAYOUT_GENERAL ||
          layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
          layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
          layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
          layout == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
      if ((value->kind == DescriptorKind::storageImage &&
           layout != VK_IMAGE_LAYOUT_GENERAL) ||
          (value->kind != DescriptorKind::storageImage && !sampledLayout) ||
          (!value->writable &&
           !(value->use.access & VK_ACCESS_SHADER_READ_BIT)))
        return "descriptor bindings require a supported image layout and "
               "declared shader access";
    } else if (contract.kind != WorkloadKind::command)
      return "command bindings require a command workload";
    if (!symbolizeViewType(static_cast<uint32_t>(bindingView(binding))))
      return "unsupported view constraint (cube views are unsupported)";
    for (const auto &channel : bindingFormat(binding)) {
      if (!symbolizeChannelPresence(static_cast<uint32_t>(channel.presence)) ||
          !symbolizeNumericFormat(static_cast<uint32_t>(channel.numeric)) ||
          channel.bits < -1 ||
          (channel.presence == ChannelPresence::present && channel.bits == 0) ||
          (channel.presence == ChannelPresence::absent && channel.bits > 0))
        return "invalid channel constraint";
    }
    auto definition = bindingDefinition(binding);
    if (bindingUse(binding).access && !bindingUse(binding).stages)
      return "image access masks require pipeline stages";
    constexpr uint32_t writeAccess =
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT |
        VK_ACCESS_MEMORY_WRITE_BIT;
    if (bindingWrites(binding)) {
      if (!definition.stages || !definition.access || !definition.usage ||
          !definition.layout || !(definition.access & writeAccess))
        return "writable bindings require a complete definition access scope";
    } else if (definition != ImageAccess{} ||
               (bindingUse(binding).access & writeAccess))
      return "read-only bindings cannot declare writes or a definition scope";
  }
  if (contract.kind == WorkloadKind::render && !attachment)
    return "render workloads require at least one attachment";
  std::vector<bool> updated(contract.bindings.size());
  for (auto index : contract.resultBindings) {
    if (index < 0 || static_cast<size_t>(index) >= updated.size() ||
        updated[index] || !bindingWrites(contract.bindings[index]))
      return "result bindings must uniquely map to writable input positions";
    updated[index] = true;
  }
  for (size_t i = 0; i != updated.size(); ++i)
    if (updated[i] != bindingWrites(contract.bindings[i]))
      return "every writable binding requires an updated result";
  return std::nullopt;
}

mlir::FunctionType contractType(mlir::MLIRContext *context,
                                const WorkloadContract &contract) {
  llvm::SmallVector<mlir::Type> inputs(contract.bindings.size(),
                                       ImageType::get(context));
  llvm::SmallVector<mlir::Type> results(contract.resultBindings.size(),
                                        ImageType::get(context));
  auto hostType = [context](HostValueKind kind) -> mlir::Type {
    switch (kind) {
    case HostValueKind::integer:
      return mlir::IntegerType::get(context, 64);
    case HostValueKind::format:
      return FormatType::get(context);
    case HostValueKind::imageKind:
      return mlir::IntegerType::get(context, 32);
    case HostValueKind::readback:
      return ReadbackType::get(context);
    case HostValueKind::extent:
      return mlir::VectorType::get({3}, mlir::IntegerType::get(context, 32));
    }
    llvm_unreachable("invalid host type");
  };
  for (auto kind : contract.hostInputs)
    inputs.push_back(hostType(kind));
  if (contract.kind == WorkloadKind::host) {
    for (auto kind : contract.hostResults)
      results.push_back(hostType(kind));
  }
  return mlir::FunctionType::get(context, inputs, results);
}

namespace {
FormatConstraintAttr encode(mlir::MLIRContext *context,
                            const FormatConstraint &format) {
  llvm::SmallVector<mlir::Attribute> channels;
  for (auto channel : format)
    channels.push_back(ChannelConstraintAttr::get(
        context, channel.presence, channel.bits, channel.numeric));
  return FormatConstraintAttr::get(context,
                                   mlir::ArrayAttr::get(context, channels));
}
ImageAccessAttr encode(mlir::MLIRContext *context, ImageAccess scope) {
  return ImageAccessAttr::get(context, scope.stages, scope.access, scope.usage,
                              scope.layout);
}
FormatConstraint decode(FormatConstraintAttr format) {
  FormatConstraint result;
  for (auto [i, attr] : llvm::enumerate(format.getChannels())) {
    auto channel = mlir::cast<ChannelConstraintAttr>(attr);
    result[i] = {channel.getPresence(), channel.getBits(),
                 channel.getNumeric()};
  }
  return result;
}
ImageAccess decode(ImageAccessAttr scope) {
  return {scope.getStages(), scope.getAccess(), scope.getUsage(),
          scope.getLayout()};
}
uint32_t pipelineStages(uint32_t shaders) {
  uint32_t result = 0;
  for (auto [shader, stage] : std::array{
           std::pair{VK_SHADER_STAGE_VERTEX_BIT,
                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT},
           std::pair{VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                     VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT},
           std::pair{VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                     VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT},
           std::pair{VK_SHADER_STAGE_GEOMETRY_BIT,
                     VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT},
           std::pair{VK_SHADER_STAGE_FRAGMENT_BIT,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT},
           std::pair{VK_SHADER_STAGE_COMPUTE_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT}})
    if (shaders & shader)
      result |= stage;
  return result ? result : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
}
} // namespace

mlir::ArrayAttr contractBindings(mlir::MLIRContext *context,
                                 const WorkloadContract &contract) {
  llvm::SmallVector<mlir::Attribute> result;
  for (const auto &binding : contract.bindings)
    result.push_back(std::visit(
        [&](const auto &value) -> mlir::Attribute {
          auto format = encode(context, value.format);
          auto view = ViewTypeAttr::get(context, value.view);
          auto use = encode(context, value.use),
               definition = encode(context, value.definition);
          if constexpr (std::is_same_v<std::decay_t<decltype(value)>,
                                       AttachmentContract>)
            return AttachmentAttr::get(
                context, value.role, value.load, value.store,
                mlir::DenseF32ArrayAttr::get(context, value.clear), format,
                view, use, definition);
          else if constexpr (std::is_same_v<std::decay_t<decltype(value)>,
                                            DescriptorContract>)
            return DescriptorAttr::get(context, value.kind, value.stages,
                                       value.writable, format, view, use,
                                       definition);
          else
            return CommandBindingAttr::get(context, value.writable, format,
                                           view, use, definition);
        },
        binding));
  return mlir::ArrayAttr::get(context, result);
}

mlir::FailureOr<WorkloadContract> readContract(ExternOp declaration) {
  auto function = declaration->getAttrOfType<mlir::TypeAttr>("function_type");
  if (!function || !mlir::isa<mlir::FunctionType>(function.getValue()) ||
      !declaration.getKindAttr() || !declaration.getBindingsAttr() ||
      !declaration.getResultBindingsAttr())
    return declaration.emitOpError(
               "requires a function type, kind, bindings and result map"),
           mlir::failure();
  auto kind = parseWorkloadKind(declaration.getKind());
  if (!kind)
    return declaration.emitOpError("unknown workload kind"), mlir::failure();
  WorkloadContract contract;
  contract.kind = *kind;
  auto type = declaration.getFunctionType();
  {
    auto decodeTypes = [&](mlir::TypeRange types, auto &output) {
      for (auto type : types) {
        if (type.isSignlessInteger(64))
          output.push_back(HostValueKind::integer);
        else if (type.isSignlessInteger(32))
          output.push_back(HostValueKind::imageKind);
        else if (mlir::isa<ReadbackType>(type))
          output.push_back(HostValueKind::readback);
        else if (mlir::isa<FormatType>(type))
          output.push_back(HostValueKind::format);
        else if (auto vector = mlir::dyn_cast<mlir::VectorType>(type);
                 vector && !vector.isScalable() &&
                 vector.getShape() == llvm::ArrayRef<int64_t>{3} &&
                 vector.getElementType().isSignlessInteger(32))
          output.push_back(HostValueKind::extent);
        else
          return false;
      }
      return true;
    };
    auto imageCount = declaration.getBindings().size();
    if (type.getNumInputs() < imageCount)
      return declaration.emitOpError("missing image operands"), mlir::failure();
    if (!decodeTypes(type.getInputs().drop_front(imageCount),
                     contract.hostInputs) ||
        (*kind == WorkloadKind::host &&
         !decodeTypes(type.getResults(), contract.hostResults)))
      return declaration.emitOpError("unsupported host value type"),
             mlir::failure();
  }

  for (auto attr : declaration.getBindings()) {
    bool fieldsValid =
        llvm::TypeSwitch<mlir::Attribute, bool>(attr)
            .Case<AttachmentAttr, DescriptorAttr, CommandBindingAttr>(
                [](auto value) {
                  auto format = value.getFormat();
                  return format && format.getChannels() &&
                         format.getChannels().size() == 6 &&
                         llvm::all_of(format.getChannels(),
                                      [](mlir::Attribute channel) {
                                        return mlir::isa<ChannelConstraintAttr>(
                                            channel);
                                      }) &&
                         value.getView() && value.getUse() &&
                         value.getDefinition();
                })
            .Default(false);
    if (!fieldsValid)
      return declaration.emitOpError(
                 "bindings require complete typed format/view/access fields"),
             mlir::failure();
    if (auto value = mlir::dyn_cast<AttachmentAttr>(attr)) {
      if (!value.getClear() || value.getClear().size() != 4)
        return declaration.emitOpError(
                   "attachment clear value requires four floats"),
               mlir::failure();
      AttachmentContract binding;
      binding.role = value.getRole();
      binding.load = value.getLoad();
      binding.store = value.getStore();
      llvm::copy(value.getClear().asArrayRef(), binding.clear.begin());
      binding.format = decode(value.getFormat());
      binding.view = value.getView().getValue();
      binding.use = decode(value.getUse());
      binding.definition = decode(value.getDefinition());
      contract.bindings.emplace_back(binding);
    } else if (auto value = mlir::dyn_cast<DescriptorAttr>(attr))
      contract.bindings.emplace_back(DescriptorContract{
          value.getKind(), value.getStages(), value.getWritable(),
          decode(value.getFormat()), value.getView().getValue(),
          decode(value.getUse()), decode(value.getDefinition())});
    else if (auto value = mlir::dyn_cast<CommandBindingAttr>(attr))
      contract.bindings.emplace_back(
          CommandContract{value.getWritable(), decode(value.getFormat()),
                          value.getView().getValue(), decode(value.getUse()),
                          decode(value.getDefinition())});
    else
      return declaration.emitOpError("bindings must be typed attachment, "
                                     "descriptor or command contracts"),
             mlir::failure();
  }
  auto mapping = declaration.getResultBindings();
  contract.resultBindings.assign(mapping.begin(), mapping.end());
  if (auto error = invalidContract(contract))
    return declaration.emitOpError(*error), mlir::failure();
  if (type != contractType(declaration.getContext(), contract))
    return declaration.emitOpError(
               "function type disagrees with workload bindings and result map"),
           mlir::failure();
  return contract;
}

AttachmentContract colorAttachment(LoadOp load) {
  AttachmentContract result;
  result.load = load;
  result.format[4].presence = result.format[5].presence =
      ChannelPresence::absent;
  result.use = {
      load == LoadOp::load ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : 0u,
      load == LoadOp::load ? VK_ACCESS_COLOR_ATTACHMENT_READ_BIT : 0u,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  result.definition = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  return result;
}
AttachmentContract depthAttachment(LoadOp load) {
  AttachmentContract result;
  result.role = AttachmentRole::depth;
  result.load = load;
  result.store = StoreOp::dontCare;
  result.clear = {1, 0, 0, 0};
  for (auto &channel : result.format)
    channel.presence = ChannelPresence::absent;
  result.format[4].presence = ChannelPresence::present;
  result.use = {
      load == LoadOp::load ? VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT : 0u,
      load == LoadOp::load ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT : 0u,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL};
  // Clears and early depth tests can write before late fragment tests. Both
  // stages must be visible to synchronization derived from this contract.
  result.definition = {VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                       VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL};
  return result;
}
DescriptorContract sampledImage(uint32_t stages) {
  DescriptorContract result;
  result.stages = stages;
  result.use = {pipelineStages(stages), VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  return result;
}
DescriptorContract combinedImageSampler(uint32_t stages) {
  auto result = sampledImage(stages);
  result.kind = DescriptorKind::combinedSampler;
  return result;
}
DescriptorContract storageImage(bool writable, uint32_t stages) {
  DescriptorContract result;
  result.kind = DescriptorKind::storageImage;
  result.stages = stages;
  result.writable = writable;
  result.use = {pipelineStages(stages),
                VK_ACCESS_SHADER_READ_BIT |
                    (writable ? VK_ACCESS_SHADER_WRITE_BIT : 0u),
                VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_LAYOUT_GENERAL};
  if (writable)
    result.definition = {pipelineStages(stages), VK_ACCESS_SHADER_WRITE_BIT,
                         VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_LAYOUT_GENERAL};
  return result;
}
} // namespace imvk::ir
