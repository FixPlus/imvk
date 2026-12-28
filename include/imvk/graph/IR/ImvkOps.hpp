#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/ImvkAttrs.hpp"
#include "imvk/graph/IR/ImvkInterfaces.hpp"
#include "imvk/graph/IR/ImvkTypes.hpp"
#include <mlir/Bytecode/BytecodeOpInterface.h>
#include <mlir/IR/OpDefinition.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Interfaces/CallInterfaces.h>
#include <mlir/Interfaces/InferTypeOpInterface.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#define GET_OP_CLASSES
#include "imvk/graph/IR/ImvkOps.h.inc"
namespace imvk::ir {
// True only for the return operand selected for swapchain presentation.
bool isPresentedOperand(mlir::OpOperand &operand);
} // namespace imvk::ir
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
