// RUN: %imvk-opt %s --imvk-compile | %FileCheck %s
// RUN: %imvk-opt %s --imvk-compile | %imvk-opt --imvk-plan-image-storage --imvk-plan-image-barriers --imvk-combine-image-barriers --imvk-plan-execution --imvk-verify-materializable | %FileCheck %s

// CHECK: func.func @frame
// CHECK-SAME: imvk.planned_version = 2 : i32
// CHECK: %[[ORIGINAL:.*]] = imvk.render_pass @produce
// CHECK-SAME: imvk.storage_ids = array<i64: 0>
// CHECK: %[[CLONE:.*]] = imvk.clone_image %[[ORIGINAL]]
// CHECK: %[[COPY_STATE:.*]]:2 = imvk.barrier %[[ORIGINAL]], %[[CLONE]]
// CHECK-SAME: imvk.storage_ids = array<i64: 0, 1>
// CHECK: imvk.copy_image %[[COPY_STATE]]#0, %[[COPY_STATE]]#1
// CHECK: imvk.compute_pass @mutate
// CHECK-SAME: imvk.storage_ids = array<i64: 1>
// CHECK-NEXT: %{{.*}} = imvk.readback_image %[[COPY_STATE]]#0

#channel = #imvk.channel<any, -1, any>
#format = #imvk.format_constraint<[#channel, #channel, #channel, #channel, #channel, #channel]>
#view = #imvk.view<any>
#unused = #imvk.access<0, 0, 0, 0>
#color = #imvk.access<1024, 256, 16, 2>
#attachment = #imvk.attachment<color, clear, store, [0.8, 0.5, 0.2, 0.0], #format, #view, #unused, #color>
#read_write = #imvk.access<2048, 96, 8, 1>
#write = #imvk.access<2048, 64, 8, 1>
#storage = #imvk.descriptor<storage_image, 32, true, #format, #view, #read_write, #write>
module attributes {imvk.ir_version = 2 : i32} {
  imvk.extern @produce : (!imvk.image) -> !imvk.image {
    kind = "render", bindings = [#attachment], result_bindings = array<i32: 0>
  }
  imvk.extern @mutate : (!imvk.image) -> !imvk.image {
    kind = "compute", bindings = [#storage], result_bindings = array<i32: 0>
  }
  func.func @frame() -> (!imvk.image {imvk.export_name = "updated"}) attributes {imvk.entry} {
    %extent = arith.constant dense<[4, 4, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %image = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    %original = imvk.render_pass @produce(%image) : (!imvk.image) -> !imvk.image
    %updated = imvk.compute_pass @mutate(%original) : (!imvk.image) -> !imvk.image
    %snapshot = imvk.readback_image %original : (!imvk.image) -> !imvk.readback
    return %updated : !imvk.image
  }
}
