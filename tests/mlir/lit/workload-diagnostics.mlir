// RUN: %imvk-opt %s --split-input-file --verify-diagnostics
module {
  func.func @frame() attributes {imvk.entry} {
    // expected-error @+1 {{unresolved workload symbol @missing}}
    %v = imvk.host_call @missing() : () -> i64
    return
  }
}

// -----
module {
  // expected-error @+1 {{host workloads require () -> i64 or format}}
  imvk.extern @bad : () -> i32 {kind = "host", bindings = [], result_bindings = array<i32>}
}

// -----
module {
  // expected-note @+1 {{workload declared here with type}}
  imvk.extern @tick : () -> i64 {kind = "host", bindings = [], result_bindings = array<i32>}
  func.func @frame() attributes {imvk.entry} {
    // expected-error @+1 {{workload kind or argument/result types disagree with declaration}}
    imvk.command_call @tick() : () -> ()
    return
  }
}

// -----
module {
  // expected-note @+1 {{see existing symbol definition here}}
  imvk.extern @duplicate : () -> i64 {kind = "host", bindings = [], result_bindings = array<i32>}
  // expected-error @+1 {{redefinition of symbol named 'duplicate'}}
  imvk.extern @duplicate : () -> i64 {kind = "host", bindings = [], result_bindings = array<i32>}
}

// -----
#channel = #imvk.channel<any, -1, any>
#format = #imvk.format_constraint<[#channel, #channel, #channel, #channel, #channel, #channel]>
#view = #imvk.view<any>
#read_write = #imvk.access<2048, 96, 8, 1>
#write = #imvk.access<2048, 64, 8, 1>
#storage = #imvk.descriptor<storage_image, 32, true, #format, #view, #read_write, #write>
module {
  // expected-error @+1 {{every writable binding requires an updated result}}
  imvk.extern @bad : (!imvk.image) -> () {kind = "compute", bindings = [#storage], result_bindings = array<i32>}
}

// -----
#channel = #imvk.channel<any, -1, any>
#format = #imvk.format_constraint<[#channel, #channel, #channel, #channel, #channel, #channel]>
#view = #imvk.view<any>
#read_write = #imvk.access<2048, 96, 8, 1>
#write = #imvk.access<2048, 64, 8, 1>
#storage = #imvk.descriptor<storage_image, 32, true, #format, #view, #read_write, #write>
module {
  // expected-error @+1 {{result bindings must uniquely map to writable input positions}}
  imvk.extern @bad : (!imvk.image) -> (!imvk.image, !imvk.image) {kind = "compute", bindings = [#storage], result_bindings = array<i32: 0, 0>}
}

// -----
#channel = #imvk.channel<any, -1, any>
#format = #imvk.format_constraint<[#channel, #channel, #channel, #channel, #channel, #channel]>
#view = #imvk.view<any>
#read_write = #imvk.access<2048, 96, 8, 1>
#write = #imvk.access<2048, 64, 8, 1>
#read = #imvk.access<2048, 32, 8, 1>
#none = #imvk.access<0, 0, 0, 0>
#storage = #imvk.descriptor<storage_image, 32, true, #format, #view, #read_write, #write>
#read_only = #imvk.descriptor<storage_image, 32, false, #format, #view, #read, #none>
module {
  imvk.extern @alias : (!imvk.image, !imvk.image) -> !imvk.image {kind = "compute", bindings = [#storage, #read_only], result_bindings = array<i32: 0>}
  func.func @frame() attributes {imvk.entry} {
    %extent = arith.constant dense<[16, 16, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %image = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    // expected-error @+1 {{conflicting writable aliases}}
    %written = imvk.compute_pass @alias(%image, %image) : (!imvk.image, !imvk.image) -> !imvk.image
    return
  }
}
