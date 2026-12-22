#include "Probe.hpp"
#include <mlir/IR/Builders.h>
#include <mlir/IR/OpImplementation.h>

#include "ProbeDialect.cpp.inc"
#define GET_OP_CLASSES
#include "ProbeOps.cpp.inc"

void imvk::probe::ImvkProbeDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "ProbeOps.cpp.inc"
      >();
}

mlir::LogicalResult imvk::probe::ImvkProbeConstant::verify() {
  if (getValue() <= 0)
    return emitOpError("requires a positive value");
  return mlir::success();
}
