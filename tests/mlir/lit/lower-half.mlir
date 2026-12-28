// RUN: %imvk-opt %s --imvk-lower-half-extent --split-input-file | %FileCheck %s
module attributes {imvk.ir_version = 2 : i32} {
  // CHECK-LABEL: func.func @dynamic
  // CHECK-DAG: arith.constant dense<2> : vector<3xi32>
  // CHECK-DAG: arith.constant dense<1> : vector<3xi32>
  // CHECK-DAG: %[[KIND:.*]] = arith.constant 2 : i32
  // CHECK: imvk.screen_extent
  // CHECK: arith.divui
  // CHECK: arith.maxui
  // CHECK-NOT: imvk.half_extent
  // CHECK: imvk.make_image {{.*}}, %[[KIND]] :
  func.func @dynamic() -> (!imvk.image {imvk.export_name = "color"}) attributes {imvk.entry} {
    %extent = imvk.screen_extent : vector<3xi32>
    %kind = arith.constant 2 : i32
    %half = imvk.half_extent %extent : vector<3xi32>
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %image = imvk.make_image %half, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    return %image : !imvk.image
  }
}
// -----
module attributes {imvk.ir_version = 2 : i32} {
  // CHECK-LABEL: func.func @static
  // CHECK-DAG: %[[KIND:.*]] = arith.constant 3 : i32
  // CHECK-DAG: %[[EXTENT:.*]] = arith.constant dense<1> : vector<3xi32>
  // CHECK-NOT: imvk.half_extent
  // CHECK-NOT: arith.divui
  // CHECK: imvk.make_image %[[EXTENT]], {{.*}}, %[[KIND]] :
  func.func @static() -> (!imvk.image {imvk.export_name = "unit3d"}) attributes {imvk.entry} {
    %extent = arith.constant dense<[3, 1, 1]> : vector<3xi32>
    %kind = arith.constant 3 : i32
    %half = imvk.half_extent %extent : vector<3xi32>
    %quarter = imvk.half_extent %half : vector<3xi32>
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %image = imvk.make_image %quarter, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    return %image : !imvk.image
  }
}
