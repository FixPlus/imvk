// RUN: %imvk-opt %s | %imvk-opt | %FileCheck %s
// RUN: %imvk-opt %s --mlir-print-op-generic | %imvk-opt | %FileCheck %s
module attributes {imvk.ir_version = 2 : i32} {
  // CHECK: imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
  %rgba = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
  // CHECK: imvk.format <b: srgb8, g: srgb8, r: srgb8, a: unorm8>
  %bgra = imvk.format <b: srgb8, g: srgb8, r: srgb8, a: unorm8>
  // CHECK: imvk.format <r: unorm5, g: unorm6, b: unorm5 | pack = 16>
  %packed = imvk.format <r: unorm5, g: unorm6, b: unorm5 | pack = 16>
  // CHECK: imvk.format <e: exponent5, b: ufloat9, g: ufloat9, r: ufloat9 | pack = 32>
  %exponent = imvk.format <e: exponent5, b: ufloat9, g: ufloat9, r: ufloat9 | pack = 32>
  // CHECK: imvk.format <x: pad8, d: unorm24 | pack = 32>
  %padding = imvk.format <x: pad8, d: unorm24 | pack = 32>
  // CHECK: imvk.format <d: sfloat32, s: uint8>
  %depth_stencil = imvk.format <d: sfloat32, s: uint8>
  // CHECK: imvk.format <r: unorm, g: unorm, b: unorm | compression = bc1_rgb>
  %bc1 = imvk.format <r: unorm, g: unorm, b: unorm | compression = bc1_rgb, block = [4, 4, 1]>
  // CHECK: imvk.format <r: srgb, g: srgb, b: srgb, a: unorm | block = [6, 6, 1], compression = astc>
  %astc = imvk.format <r: srgb, g: srgb, b: srgb, a: unorm | compression = astc, block = [6, 6, 1]>
  // CHECK: imvk.format <r: srgb, g: srgb, b: srgb, a: unorm | block = [3, 3, 3], compression = astc>
  %astc3d = imvk.format <r: srgb, g: srgb, b: srgb, a: unorm | compression = astc, block = [3, 3, 3]>
  // CHECK: imvk.format <plane<y: unorm8>, plane<cb: unorm8, cr: unorm8 | subsample = [2, 2]>>
  %planes = imvk.format <plane<y: unorm8 | subsample = [1, 1]>, plane<cb: unorm8, cr: unorm8 | subsample = [2, 2]>>
  // CHECK: imvk.format <plane<y: unorm10, x: pad6 | pack = 16>, plane<cb: unorm10, x: pad6, cr: unorm10, x: pad6 | pack = 16, subsample = [2, 2]>>
  %padded_planes = imvk.format <plane<y: unorm10, x: pad6 | pack = 16>, plane<cb: unorm10, x: pad6, cr: unorm10, x: pad6 | subsample = [2, 2], pack = 16>>
  // CHECK: imvk.format <y: unorm8, cb: unorm8, y: unorm8, cr: unorm8 | block = [2, 1, 1]>
  %interleaved = imvk.format <y: unorm8, cb: unorm8, y: unorm8, cr: unorm8 | block = [2, 1, 1]>
  // CHECK: imvk.format <undefined>
  %undefined = imvk.format <undefined>
  // CHECK: imvk.format_explicit "VK_FORMAT_R16G16_SFIXED5_NV"
  %vendor = imvk.format_explicit "VK_FORMAT_R16G16_SFIXED5_NV"
  // CHECK: imvk.format_explicit "VK_FORMAT_A4R4G4B4_UNORM_PACK16_EXT"
  %alias = imvk.format_explicit "VK_FORMAT_A4R4G4B4_UNORM_PACK16_EXT"
}
