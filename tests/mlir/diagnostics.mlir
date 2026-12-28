// RUN: %imvk-opt %s --split-input-file --verify-diagnostics
// expected-error @+1 {{requires imvk.ir_version = 2 : i32}}
module attributes {imvk.ir_version = 1 : i32} {}

// -----
module {
  // expected-error @+1 {{imvk.entry requires a defined single-block func with no arguments}}
  func.func @frame(%arg: i64) attributes {imvk.entry} { return }
}

// -----
module {
  // expected-error @+1 {{imvk.entry requires a defined single-block func with no arguments}}
  func.func @frame() attributes {imvk.entry} {
    return
  ^unreachable:
    return
  }
}

// -----
module {
  func.func @counts() {
    %extent = arith.constant dense<[16, 16, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %bad = arith.constant -1 : i64
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    // expected-error @+1 {{counts must be positive uint32 values before narrowing}}
    %image = imvk.make_image %extent, %format, %bad, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    return
  }
}

// -----
module {
  func.func @bad_kind() {
    %extent = arith.constant dense<[16, 1, 2]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    // expected-error @+1 {{extent is incompatible with its explicit kind}}
    %image = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    return
  }
}

// -----
module {
  // expected-error @+1 {{an entry may present at most one result}}
  func.func @frame() -> (!imvk.image {imvk.export_name = "a", imvk.presented}, !imvk.image {imvk.export_name = "b", imvk.presented}) attributes {imvk.entry} {
    %extent = arith.constant dense<[16, 16, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %image = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    return %image, %image : !imvk.image, !imvk.image
  }
}

// -----
module {
  // expected-error @+1 {{imvk.presented requires a unit attribute on an image entry result}}
  func.func @frame() -> (!imvk.image {imvk.export_name = "color", imvk.presented = true}) attributes {imvk.entry} {
    %extent = arith.constant dense<[16, 16, 1]> : vector<3xi32>
    %kind = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
    %image = imvk.make_image %extent, %format, %one, %one, %kind : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    return %image : !imvk.image
  }
}

// -----
module {
  // expected-error @+1 {{imvk.presented requires a unit attribute on an image entry result}}
  func.func private @helper() -> (!imvk.image {imvk.presented})
}

// -----
// expected-error @+1 {{imvk.presented belongs on an entry result}}
module attributes {imvk.presented} {}
