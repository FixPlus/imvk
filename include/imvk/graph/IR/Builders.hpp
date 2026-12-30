#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/Contracts.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include <array>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>

namespace imvk::ir {
struct ExtentValue {
  mlir::Value components;
  mlir::Value kind;
};
struct NamedOutput {
  llvm::StringRef name;
  mlir::Value image;
  bool presented = false;
};

// Owns ordinary MLIR operations, not a second graph representation. The caller
// keeps the context alive and supplies valid, same-entry SSA operands.
class GraphBuilder {
public:
  explicit GraphBuilder(mlir::MLIRContext &context,
                        llvm::StringRef entry = "frame");
  mlir::ModuleOp module() const { return *m_module; }
  mlir::func::FuncOp entry() const { return m_entry; }
  mlir::OpBuilder &builder() { return m_builder; }
  void setLocation(mlir::Location location) { m_location = location; }
  mlir::Location location() const { return m_location; }
  mlir::OwningOpRef<mlir::ModuleOp> takeModule();

  mlir::Value integer(uint64_t value);
  mlir::Value kind(ImageKind value);
  mlir::Value format(uint32_t value);
  mlir::Value formatExplicit(llvm::StringRef name);
  ExtentValue extent(std::array<uint32_t, 3> components,
                     std::optional<ImageKind> kind = std::nullopt);
  ExtentValue screenExtent();
  ExtentValue halfExtent(ExtentValue extent);
  ExtentValue imageExtent(mlir::Value image);
  mlir::Value makeImage(ExtentValue extent, mlir::Value format,
                        mlir::Value layers = {}, mlir::Value mips = {});
  mlir::Value readbackImage(mlir::Value image);
  mlir::Value cloneImage(mlir::Value image);
  mlir::Value copyImage(mlir::Value source, mlir::Value destination);
  mlir::Value resizeImage(mlir::Value image, ExtentValue extent);
  mlir::Value convertFormat(mlir::Value image, mlir::Value format);
  mlir::Value convertResizeImage(mlir::Value image, ExtentValue extent,
                                 mlir::Value format);
  mlir::Value assumeCompatibleFormat(mlir::Value image);
  mlir::Value assumeCompatibleExtents(mlir::Value image);
  mlir::Value barrier(mlir::Value image, uint32_t oldLayout,
                      uint32_t newLayout);
  mlir::ResultRange barrier(mlir::ValueRange images,
                            llvm::ArrayRef<int32_t> oldLayouts,
                            llvm::ArrayRef<int32_t> newLayouts);

  mlir::FailureOr<ExternOp> declareWorkload(llvm::StringRef name,
                                            const WorkloadContract &contract);
  mlir::FailureOr<llvm::SmallVector<mlir::Value>>
  call(ExternOp declaration, mlir::ValueRange operands = {});
  mlir::LogicalResult setOutputs(llvm::ArrayRef<NamedOutput> outputs);

private:
  mlir::VectorType extentType() const;
  mlir::OpBuilder m_builder;
  mlir::OwningOpRef<mlir::ModuleOp> m_module;
  mlir::func::FuncOp m_entry;
  mlir::Location m_location;
};
} // namespace imvk::ir
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
