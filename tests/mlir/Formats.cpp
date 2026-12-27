#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include <gtest/gtest.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Transforms/Passes.h>
#include <stdexcept>
#include <vulkan/vulkan_core.h>

namespace imvk::ir {
namespace {
std::string print(mlir::ModuleOp module, bool generic = false) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream, mlir::OpPrintingFlags().printGenericOpForm(generic));
  return text;
}
mlir::OwningOpRef<mlir::ModuleOp> parse(mlir::MLIRContext &context,
                                        llvm::StringRef operation) {
  return mlir::parseSourceString<mlir::ModuleOp>(
      "module { %f = " + operation.str() + " }", &context);
}

TEST(Formats, EveryRegisteredFormatAndAliasRoundTrips) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  unsigned semantic = 0;
  for (const auto &format : formatRegistry()) {
    SCOPED_TRACE(format.name.str());
    auto operation = "imvk.format_explicit \"" + format.name.str() + "\"";
    if (!format.description.empty()) {
      operation = "imvk.format " + format.description.str();
      ++semantic;
    }
    auto source = parse(context, operation);
    ASSERT_TRUE(source);
    auto result = source->getBody()->front().getResult(0);
    EXPECT_EQ(constantFormat(result), format.value);
    for (bool generic : {false, true}) {
      auto restored = mlir::parseSourceString<mlir::ModuleOp>(
          print(*source, generic), &context);
      ASSERT_TRUE(restored);
      EXPECT_EQ(constantFormat(restored->getBody()->front().getResult(0)),
                format.value);
      EXPECT_EQ(print(*restored), print(*source));
    }
    // Test the folded attribute as well, including quoted vendor enum names.
    std::string attribute;
    llvm::raw_string_ostream stream(attribute);
    mlir::Attribute foldedAttribute = FormatAttr::get(&context, format.value);
    foldedAttribute.print(stream);
    auto folded = mlir::parseSourceString<mlir::ModuleOp>(
        "module attributes {test.format = " + attribute + "} {}", &context);
    ASSERT_TRUE(folded);
    EXPECT_EQ((*folded)->getAttrOfType<FormatAttr>("test.format").getValue(),
              format.value);
  }
  EXPECT_EQ(semantic,
            271u); // Core/KHR/EXT vocabulary plus undefined in 1.4.363.
}

TEST(Formats, SemanticDescriptionsHaveExactVulkanIdentity) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  const std::pair<llvm::StringRef, uint32_t> fixtures[] = {
      {"<r: unorm8, g: unorm8, b: unorm8, a: unorm8>",
       VK_FORMAT_R8G8B8A8_UNORM},
      {"<b: srgb8, g: srgb8, r: srgb8, a: unorm8>", VK_FORMAT_B8G8R8A8_SRGB},
      {"<r: unorm5, g: unorm6, b: unorm5 | pack = 16>",
       VK_FORMAT_R5G6B5_UNORM_PACK16},
      {"<a: unorm8, b: unorm8, g: unorm8, r: unorm8 | pack = 32>",
       VK_FORMAT_A8B8G8R8_UNORM_PACK32},
      {"<b: ufloat10, g: ufloat11, r: ufloat11 | pack = 32>",
       VK_FORMAT_B10G11R11_UFLOAT_PACK32},
      {"<e: exponent5, b: ufloat9, g: ufloat9, r: ufloat9 | pack = 32>",
       VK_FORMAT_E5B9G9R9_UFLOAT_PACK32},
      {"<x: pad8, d: unorm24 | pack = 32>", VK_FORMAT_X8_D24_UNORM_PACK32},
      {"<d: sfloat32, s: uint8>", VK_FORMAT_D32_SFLOAT_S8_UINT},
      {"<r: unorm, g: unorm, b: unorm | compression = bc1_rgb>",
       VK_FORMAT_BC1_RGB_UNORM_BLOCK},
      {"<r: unorm, g: unorm, b: unorm, a: unorm | compression = bc1_rgba>",
       VK_FORMAT_BC1_RGBA_UNORM_BLOCK},
      {"<r: unorm, g: unorm, b: unorm, a: unorm | compression = etc2_rgba1>",
       VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK},
      {"<r: snorm, g: snorm | compression = eac_rg11>",
       VK_FORMAT_EAC_R11G11_SNORM_BLOCK},
      {"<r: srgb, g: srgb, b: srgb, a: unorm | compression = astc, block = [6, "
       "6, 1]>",
       VK_FORMAT_ASTC_6x6_SRGB_BLOCK},
      {"<plane<y: unorm8>, plane<cb: unorm8, cr: unorm8 | subsample = [2, 2]>>",
       VK_FORMAT_G8_B8R8_2PLANE_420_UNORM},
      {"<plane<y: unorm10, x: pad6 | pack = 16>, plane<cb: unorm10, x: pad6, "
       "cr: unorm10, x: pad6 | subsample = [2, 2], pack = 16>>",
       VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16},
      {"<y: unorm8, cb: unorm8, y: unorm8, cr: unorm8 | block = [2, 1, 1]>",
       VK_FORMAT_G8B8G8R8_422_UNORM},
      // The native SDK may predate 3D ASTC. Its enum identity is stable; alpha
      // remains linear UNORM even when the XML component is tagged SRGB.
      {"<r: srgb, g: srgb, b: srgb, a: unorm | compression = astc, block = [3, "
       "3, 3]>",
       1000288001u},
      {"<undefined>", VK_FORMAT_UNDEFINED}};
  for (auto [description, expected] : fixtures) {
    SCOPED_TRACE(description.str());
    auto source = parse(context, "imvk.format " + description.str());
    ASSERT_TRUE(source);
    EXPECT_EQ(constantFormat(source->getBody()->front().getResult(0)),
              expected);
  }
}

TEST(Formats, InvalidDescriptionsAndNamesDiagnose) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  const std::pair<llvm::StringRef, llvm::StringRef> invalid[] = {
      {"imvk.format <r: unorm7>", "no registered Vulkan format"},
      {"imvk.format <r: unorm5, g: unorm6, b: unorm5>",
       "no registered Vulkan format"},
      {"imvk.format <r: unorm8, r: unorm8>", "no registered Vulkan format"},
      {"imvk.format <r: unorm8 | pack = 32>", "no registered Vulkan format"},
      {"imvk.format <r: unorm8 | compression = bc4>",
       "no registered Vulkan format"},
      {"imvk.format <r: unorm | compression = unknown>",
       "no registered Vulkan format"},
      {"imvk.format <r: unorm | compression = bc4, block = [1, 1, 1]>",
       "no registered Vulkan format"},
      {"imvk.format <r: unorm8 | pack = 8, pack = 8>",
       "duplicate format qualifier"},
      {"imvk.format <r: unorm8 | mystery = 1>", "unknown format qualifier"},
      {"imvk.format <plane<plane<r: unorm8>>>", "planes cannot be nested"},
      {"imvk.format <r: unorm8 | subsample = [1, 1]>",
       "qualifier is not valid in this context"},
      {"imvk.format <r: unorm8 | block = [0, 1, 1]>",
       "dimensions must be positive"},
      {"imvk.format <37>", "expected valid keyword"},
      {"imvk.format_explicit \"VK_FORMAT_UNKNOWN_VENDOR\"",
       "unknown Vulkan format enum name"},
      {"imvk.format_explicit \"VK_FORMAT_MAX_ENUM\"",
       "unknown Vulkan format enum name"},
      {"imvk.format_explicit \"vk_format_r8_unorm\"",
       "unknown Vulkan format enum name"},
      {"imvk.format <\"VK_FORMAT_R16G16_SFIXED5_NV\">",
       "vendor formats require imvk.format_explicit"}};
  for (auto [operation, expected] : invalid) {
    SCOPED_TRACE(operation.str());
    std::string diagnostic;
    mlir::ScopedDiagnosticHandler handler(
        &context, [&](mlir::Diagnostic &message) {
          llvm::raw_string_ostream stream(diagnostic);
          message.print(stream);
          return mlir::success();
        });
    EXPECT_FALSE(parse(context, operation));
    EXPECT_NE(diagnostic.find(expected.str()), std::string::npos) << diagnostic;
  }
}

TEST(Formats, FoldingUnifiesSemanticExplicitAndAliasedConstants) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  auto source = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    module {
      func.func @formats() -> (!imvk.format, !imvk.format, !imvk.format) {
        %a = imvk.format <a: unorm4, r: unorm4, g: unorm4, b: unorm4 | pack = 16>
        %b = imvk.format_explicit "VK_FORMAT_A4R4G4B4_UNORM_PACK16"
        %c = imvk.format_explicit "VK_FORMAT_A4R4G4B4_UNORM_PACK16_EXT"
        return %a, %b, %c : !imvk.format, !imvk.format, !imvk.format
      }
      func.func @vendor() -> !imvk.format {
        %v = imvk.format_explicit "VK_FORMAT_R16G16_S10_5_NV"
        return %v : !imvk.format
      }
    })mlir",
                                                        &context);
  ASSERT_TRUE(source);
  mlir::PassManager manager(&context);
  manager.addPass(mlir::createCanonicalizerPass());
  manager.addPass(mlir::createCSEPass());
  ASSERT_TRUE(mlir::succeeded(manager.run(*source)));
  auto function = source->lookupSymbol<mlir::func::FuncOp>("formats");
  auto values = function.getBody().front().getTerminator()->getOperands();
  EXPECT_EQ(values[0], values[1]);
  EXPECT_EQ(values[0], values[2]);
  EXPECT_TRUE(values[0].getDefiningOp<FormatOp>());
  auto vendor = source->lookupSymbol<mlir::func::FuncOp>("vendor");
  EXPECT_TRUE(vendor.getBody()
                  .front()
                  .getTerminator()
                  ->getOperand(0)
                  .getDefiningOp<FormatExplicitOp>());
  auto restored =
      mlir::parseSourceString<mlir::ModuleOp>(print(*source), &context);
  ASSERT_TRUE(restored);
  EXPECT_EQ(print(*restored), print(*source));
}

TEST(Formats, BuilderSelectsSemanticOrExplicitOperation) {
  mlir::MLIRContext context;
  GraphBuilder builder(context);
  EXPECT_TRUE(
      builder.format(VK_FORMAT_R8G8B8A8_UNORM).getDefiningOp<FormatOp>());
  EXPECT_TRUE(builder.format(VK_FORMAT_R16G16_SFIXED5_NV)
                  .getDefiningOp<FormatExplicitOp>());
  EXPECT_EQ(constantFormat(builder.formatExplicit("VK_FORMAT_A8_UNORM_KHR")),
            VK_FORMAT_A8_UNORM);
  EXPECT_THROW(builder.format(999999), std::invalid_argument);
  EXPECT_THROW(builder.formatExplicit("VK_FORMAT_UNKNOWN"),
               std::invalid_argument);
  EXPECT_EQ(builder.module()
                ->getAttrOfType<mlir::IntegerAttr>("imvk.ir_version")
                .getInt(),
            2);
}
} // namespace
} // namespace imvk::ir
