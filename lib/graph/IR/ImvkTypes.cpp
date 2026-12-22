#include "imvk/graph/IR/ImvkTypes.hpp"
#include "imvk/graph/IR/ImvkDialect.hpp"
#include <llvm/ADT/TypeSwitch.h>
#include <mlir/IR/DialectImplementation.h>

#define GET_TYPEDEF_CLASSES
#include "imvk/graph/IR/ImvkTypes.cpp.inc"

void imvk::ir::ImvkDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "imvk/graph/IR/ImvkTypes.cpp.inc"
      >();
}
