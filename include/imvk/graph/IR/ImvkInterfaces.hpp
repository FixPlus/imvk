#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <mlir/IR/OpDefinition.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>

namespace imvk::ir {
struct ImageMetadata {
  mlir::Value extent, kind, format, layers, mips;
};
ImageMetadata imageMetadata(mlir::Value image);

struct RuntimeResource : mlir::SideEffects::Resource::Base<RuntimeResource> {
  llvm::StringRef getName() final { return "imvk.runtime"; }
};
struct CommandResource : mlir::SideEffects::Resource::Base<CommandResource> {
  llvm::StringRef getName() final { return "imvk.commands"; }
};
struct ImageStorageResource
    : mlir::SideEffects::Resource::Base<ImageStorageResource> {
  llvm::StringRef getName() final { return "imvk.image_storage"; }
};
} // namespace imvk::ir
#include "imvk/graph/IR/ImvkInterfaces.h.inc"
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
