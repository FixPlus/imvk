// RUN: %imvk-opt %s | %imvk-opt | %FileCheck %s
// RUN: %imvk-opt %s --mlir-print-op-generic | %imvk-opt | %FileCheck %s
module attributes {imvk.ir_version = 2 : i32} {
  // CHECK: func.func @frame() -> (!imvk.image {imvk.export_name = "output", imvk.presented})
  func.func @frame() -> (!imvk.image {imvk.export_name = "output", imvk.presented}) attributes {imvk.entry} {
    %extent = arith.constant dense<[3, 1, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %image = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    %clone = imvk.clone_image %image : (!imvk.image) -> !imvk.image
    // CHECK: imvk.clone_image
    return %clone : !imvk.image
  }
}
