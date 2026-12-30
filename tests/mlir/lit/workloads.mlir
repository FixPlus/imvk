// RUN: %imvk-opt %s --canonicalize --cse | %imvk-opt | %FileCheck %s
#channel = #imvk.channel<any, -1, any>
#format = #imvk.format_constraint<[#channel, #channel, #channel, #channel, #channel, #channel]>
#view = #imvk.view<any>
#read_write = #imvk.access<2048, 96, 8, 1>
#write = #imvk.access<2048, 64, 8, 1>
#storage = #imvk.descriptor<storage_image, 32, true, #format, #view, #read_write, #write>
module attributes {imvk.ir_version = 2 : i32} {
  // CHECK: imvk.extern @compute.writer
  imvk.extern @compute.writer : (!imvk.image) -> !imvk.image {kind = "compute", bindings = [#storage], result_bindings = array<i32: 0>}
  imvk.extern @tick : () -> i64 {kind = "host", bindings = [], result_bindings = array<i32>}
  imvk.extern @mixed : (i64, !imvk.format, vector<3xi32>, i32) -> (i64, !imvk.format, vector<3xi32>, i32) {kind = "host", bindings = [], result_bindings = array<i32>}
  imvk.extern @sink : (i64, !imvk.format, vector<3xi32>, i32) -> () {kind = "host", bindings = [], result_bindings = array<i32>}
  imvk.extern @empty : () -> () {kind = "host", bindings = [], result_bindings = array<i32>}
  func.func @frame() -> (!imvk.image {imvk.export_name = "color"}) attributes {imvk.entry} {
    // CHECK: imvk.host_call @tick
    %a = imvk.host_call @tick() : () -> i64
    // CHECK: imvk.host_call @tick
    %b = imvk.host_call @tick() : () -> i64
    %extent = arith.constant dense<[16, 16, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    // CHECK: imvk.host_call @mixed
    %n, %f, %e, %k = imvk.host_call @mixed(%one, %format, %extent, %kind) : (i64, !imvk.format, vector<3xi32>, i32) -> (i64, !imvk.format, vector<3xi32>, i32)
    // CHECK: imvk.host_call @sink
    imvk.host_call @sink(%n, %f, %e, %k) : (i64, !imvk.format, vector<3xi32>, i32) -> ()
    // CHECK: imvk.host_call @empty
    imvk.host_call @empty() : () -> ()
    %image = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    // CHECK: %[[WRITTEN:.*]] = imvk.compute_pass @compute.writer
    %written = imvk.compute_pass @compute.writer(%image) : (!imvk.image) -> !imvk.image
    // CHECK: return %[[WRITTEN]] : !imvk.image
    return %written : !imvk.image
  }
}
