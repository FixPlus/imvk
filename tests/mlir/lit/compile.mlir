// RUN: %imvk-opt %s --imvk-compile | %imvk-opt --imvk-plan-image-storage --imvk-plan-image-barriers --imvk-combine-image-barriers --imvk-verify-materializable | %FileCheck %s
#channel = #imvk.channel<any, -1, any>
#format = #imvk.format_constraint<[#channel, #channel, #channel, #channel, #channel, #channel]>
#view = #imvk.view<any>
#read_write = #imvk.access<2048, 96, 8, 1>
#write = #imvk.access<2048, 64, 8, 1>
#storage = #imvk.descriptor<storage_image, 32, true, #format, #view, #read_write, #write>
module attributes {imvk.ir_version = 2 : i32} {
  imvk.extern @writer : (!imvk.image) -> !imvk.image {
    kind = "compute", bindings = [#storage], result_bindings = array<i32: 0>
  }
  // CHECK-LABEL: func.func @frame
  // CHECK-SAME: imvk.plan_stage = "materializable"
  // CHECK-SAME: imvk.planned_version = 2 : i32
  // CHECK-SAME: imvk.resource_plan = [
  // CHECK: imvk.make_image
  // CHECK-SAME: imvk.storage_roots = array<i64: 0>
  // CHECK: imvk.barrier
  // CHECK-SAME: destination_scopes = [#imvk.access<2048, 96, 0, 1>]
  // CHECK: imvk.compute_pass @writer
  // CHECK: imvk.clone_image
  // CHECK-SAME: imvk.storage_roots = array<i64: 1>
  // CHECK: imvk.barrier
  // CHECK-SAME: destination_scopes = [#imvk.access<4096, 2048, 0, 6>, #imvk.access<4096, 4096, 0, 7>]
  // CHECK-SAME: -> (!imvk.image, !imvk.image)
  // CHECK: imvk.copy_image
  // CHECK: imvk.barrier
  // CHECK-SAME: destination_scopes = [#imvk.access<2048, 96, 0, 1>]
  // CHECK: imvk.compute_pass @writer
  // CHECK: return
  func.func @frame() -> (!imvk.image {imvk.export_name = "old"}, !imvk.image {imvk.export_name = "new"}) attributes {imvk.entry} {
    %extent = arith.constant dense<[8, 8, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %image = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    %first = imvk.compute_pass @writer(%image) : (!imvk.image) -> !imvk.image
    %second = imvk.compute_pass @writer(%first) : (!imvk.image) -> !imvk.image
    return %first, %second : !imvk.image, !imvk.image
  }
  // CHECK-LABEL: func.func @batch_motion
  // CHECK: imvk.make_image
  // CHECK-NOT: imvk.barrier
  // CHECK: imvk.make_image
  // CHECK: imvk.barrier
  // CHECK-SAME: destination_scopes = [#imvk.access<8192, 0, 0, 1>, #imvk.access<8192, 0, 0, 1>]
  // CHECK-SAME: old_layouts = array<i32: 0, 0>
  // CHECK-SAME: -> (!imvk.image, !imvk.image)
  // CHECK-NOT: imvk.barrier
  // CHECK: return
  func.func @batch_motion() -> (!imvk.image {imvk.export_name = "a"}, !imvk.image {imvk.export_name = "b"}) attributes {imvk.entry} {
    %extent = arith.constant dense<[8, 8, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %image_a = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    %a = imvk.barrier %image_a {old_layouts = array<i32: 0>, new_layouts = array<i32: 1>} : (!imvk.image) -> !imvk.image
    %image_b = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    %b = imvk.barrier %image_b {old_layouts = array<i32: 0>, new_layouts = array<i32: 1>} : (!imvk.image) -> !imvk.image
    return %a, %b : !imvk.image, !imvk.image
  }
}
