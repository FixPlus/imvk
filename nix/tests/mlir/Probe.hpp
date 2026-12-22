#pragma once

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Dialect.h>
#include <mlir/IR/OpDefinition.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>

#include "ProbeDialect.h.inc"
#define GET_OP_CLASSES
#include "ProbeOps.h.inc"
