#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include <gtest/gtest.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>

namespace imvk::ir {
namespace {
TEST(Dialect, SourceCanBeDestroyedAfterClone) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  auto source = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    module attributes {imvk.ir_version = 2 : i32} {
      func.func @frame() -> (!imvk.image {imvk.export_name = "color"}) attributes {imvk.entry} {
        %extent = arith.constant dense<[16, 1, 1]> : vector<3xi32>
        %kind = arith.constant 3 : i32
        %one = arith.constant 1 : i64
        %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
        %image = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
        return %image : !imvk.image
      }
    })mlir",
                                                        &context);
  ASSERT_TRUE(source);
  mlir::IRMapping mapping;
  mlir::OwningOpRef<mlir::ModuleOp> clone(
      mlir::cast<mlir::ModuleOp>(source->getOperation()->clone(mapping)));
  source = nullptr;
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*clone)));
  MakeImageOp image;
  clone->walk([&](MakeImageOp op) { image = op; });
  ASSERT_TRUE(image);
  EXPECT_EQ(image.getImageMetadata(0).kind, image.getKind());
  EXPECT_EQ(image.getUpdatedOperand(0), -1);
  EXPECT_FALSE(mlir::isMemoryEffectFree(image));
  EXPECT_FALSE(mlir::isSpeculatable(image));
}

TEST(Dialect, ZeroBitChannelMeansAbsent) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  auto unconstrained = anyFormat(&context);
  auto channels = llvm::to_vector(unconstrained.getChannels());
  channels[0] = ChannelConstraintAttr::get(&context, ChannelPresence::any, 0,
                                           NumericFormat::unorm);
  auto constraint = FormatConstraintAttr::get(
      &context, mlir::ArrayAttr::get(&context, channels));
  EXPECT_FALSE(isFormatCompatible(constraint, 37)); // R8G8B8A8_UNORM
  EXPECT_TRUE(isFormatCompatible(constraint, 126)); // D32_SFLOAT
  EXPECT_EQ(constraint,
            FormatConstraintAttr::get(&context, constraint.getChannels()));
}

TEST(Dialect, NumericFormatSyntaxIsRejected) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  unsigned count = 0;
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &) {
    ++count;
    return mlir::success();
  });
  auto module = mlir::parseSourceString<mlir::ModuleOp>(
      "module { %f = imvk.format <37> }", &context);
  EXPECT_FALSE(module);
  EXPECT_GT(count, 0u);
}

TEST(Dialect, PresentationOperationIsNotRegistered) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  EXPECT_FALSE(mlir::RegisteredOperationName::lookup("imvk.present", &context));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_FALSE(mlir::parseSourceString<mlir::ModuleOp>(
      "module { func.func @frame(%image: !imvk.image) { "
      "imvk.present %image : !imvk.image return } }",
      &context));
}

TEST(Dialect, ReservedBufferTypeIsNotRegistered) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_FALSE(mlir::parseSourceString<mlir::ModuleOp>(
      "module { func.func private @unsupported(!imvk.buffer) }", &context));
}
} // namespace
} // namespace imvk::ir
