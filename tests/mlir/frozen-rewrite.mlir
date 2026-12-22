// RUN: %imvk-opt %s --imvk-insert-format-conversions --verify-diagnostics
// expected-error@+1 {{resource-affecting rewrites require logical input without a frozen storage plan}}
module attributes {imvk.ir_version = 1 : i32} {
  func.func @frame() attributes {imvk.entry, imvk.resource_plan = []} {
    return
  }
}
