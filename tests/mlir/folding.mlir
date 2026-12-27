// RUN: %imvk-opt %s --canonicalize --cse | %FileCheck %s
module {
  // CHECK-LABEL: func.func @provenance
  func.func @provenance() -> i32 {
    %extent = arith.constant dense<[3, 1, 1]> : vector<3xi32>
    %kind = arith.constant 3 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %half = imvk.half_extent %extent : vector<3xi32>
    %quarter = imvk.half_extent %half : vector<3xi32>
    %image = imvk.make_image %quarter, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    %observed = imvk.image_kind %image : (!imvk.image) -> i32
    // CHECK-DAG: %[[K:.*]] = arith.constant 3 : i32
    // CHECK-DAG: arith.constant dense<1> : vector<3xi32>
    // CHECK: imvk.make_image
    // CHECK: return %[[K]] : i32
    return %observed : i32
  }
  // CHECK-LABEL: func.func @unsigned
  func.func @unsigned() -> vector<3xi32> {
    %input = arith.constant dense<[-1, 0, 3]> : vector<3xi32>
    %half = imvk.half_extent %input : vector<3xi32>
    // CHECK: arith.constant dense<[2147483647, 1, 1]> : vector<3xi32>
    // CHECK-NOT: imvk.half_extent
    return %half : vector<3xi32>
  }
}
