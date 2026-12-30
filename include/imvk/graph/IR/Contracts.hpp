#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/ImvkAttrs.hpp"
#include <array>
#include <bit>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/Support/LogicalResult.h>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace imvk::ir {
class ExternOp;
enum class WorkloadKind { host, render, compute, command };
enum class HostValueKind { integer, format, imageKind, extent, readback };

// Context-independent descriptions. Registries own these rather than borrowing
// attributes from an editable module or a separately owned MLIR context.
struct ChannelConstraint {
  ChannelPresence presence = ChannelPresence::any;
  int32_t bits = -1;
  NumericFormat numeric = NumericFormat::any;
  bool operator==(const ChannelConstraint &) const = default;
};
using FormatConstraint = std::array<ChannelConstraint, 6>;
struct ImageAccess {
  uint32_t stages = 0, access = 0, usage = 0, layout = 0;
  bool operator==(const ImageAccess &) const = default;
};
struct AttachmentContract {
  AttachmentRole role = AttachmentRole::color;
  LoadOp load = LoadOp::clear;
  StoreOp store = StoreOp::store;
  std::array<float, 4> clear{0.8F, 0.5F, 0.2F, 0.0F};
  FormatConstraint format;
  ViewType view = ViewType::any;
  ImageAccess use, definition;
  bool operator==(const AttachmentContract &other) const {
    for (unsigned i = 0; i != clear.size(); ++i)
      if (std::bit_cast<uint32_t>(clear[i]) !=
          std::bit_cast<uint32_t>(other.clear[i]))
        return false;
    return role == other.role && load == other.load && store == other.store &&
           format == other.format && view == other.view && use == other.use &&
           definition == other.definition;
  }
};
struct DescriptorContract {
  DescriptorKind kind = DescriptorKind::sampledImage;
  uint32_t stages = 0;
  bool writable = false;
  FormatConstraint format;
  ViewType view = ViewType::any;
  ImageAccess use, definition;
  bool operator==(const DescriptorContract &) const = default;
};
struct CommandContract {
  bool writable = false;
  FormatConstraint format;
  ViewType view = ViewType::any;
  ImageAccess use, definition;
  bool operator==(const CommandContract &) const = default;
};
using BindingContract =
    std::variant<AttachmentContract, DescriptorContract, CommandContract>;
struct WorkloadContract {
  WorkloadKind kind = WorkloadKind::command;
  std::vector<HostValueKind> hostResults;
  std::vector<BindingContract> bindings;
  // Result j updates input resultBindings[j]; the reverse map is derived.
  std::vector<int32_t> resultBindings;
  std::vector<HostValueKind> hostInputs;
  bool operator==(const WorkloadContract &) const = default;
};

bool bindingWrites(const BindingContract &binding);
const FormatConstraint &bindingFormat(const BindingContract &binding);
ViewType bindingView(const BindingContract &binding);
const ImageAccess &bindingUse(const BindingContract &binding);
const ImageAccess &bindingDefinition(const BindingContract &binding);
llvm::StringRef workloadKindName(WorkloadKind kind);
std::optional<WorkloadKind> parseWorkloadKind(llvm::StringRef name);
std::optional<std::string> invalidContract(const WorkloadContract &contract);

// Call after invalidContract has succeeded; malformed declarations are decoded
// with diagnostics by readContract before any runtime binding is attempted.
mlir::FunctionType contractType(mlir::MLIRContext *context,
                                const WorkloadContract &contract);
mlir::ArrayAttr contractBindings(mlir::MLIRContext *context,
                                 const WorkloadContract &contract);
mlir::FailureOr<WorkloadContract> readContract(ExternOp declaration);

AttachmentContract colorAttachment(LoadOp load = LoadOp::clear);
AttachmentContract depthAttachment(LoadOp load = LoadOp::clear);
DescriptorContract sampledImage(uint32_t shaderStages = 0x11);
DescriptorContract combinedImageSampler(uint32_t shaderStages = 0x11);
DescriptorContract storageImage(bool writable = false,
                                uint32_t shaderStages = 0x20);
} // namespace imvk::ir
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
