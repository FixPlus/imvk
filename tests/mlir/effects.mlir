// RUN: %imvk-opt %s --cse --canonicalize | %FileCheck %s
module {
  // CHECK-LABEL: func.func @fresh
  func.func @fresh() -> (!imvk.image, !imvk.image) {
    %extent = arith.constant dense<[16, 16, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    // CHECK: %[[A:.*]] = imvk.make_image
    %a = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    // CHECK: %[[B:.*]] = imvk.make_image
    %b = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    // CHECK: imvk.clone_image
    %unused = imvk.clone_image %a : (!imvk.image) -> !imvk.image
    // CHECK: return %[[A]], %[[B]]
    return %a, %b : !imvk.image, !imvk.image
  }
  // CHECK-LABEL: func.func @screen
  func.func @screen() {
    // CHECK: imvk.screen_extent
    %a = imvk.screen_extent : vector<3xi32>
    // CHECK: imvk.screen_extent
    %b = imvk.screen_extent : vector<3xi32>
    return
  }
}
