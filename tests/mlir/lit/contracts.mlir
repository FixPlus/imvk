// RUN: %imvk-opt %s | %imvk-opt | %FileCheck %s
#channel = #imvk.channel<any, -1, any>
#format = #imvk.format_constraint<[#channel, #channel, #channel, #channel, #channel, #channel]>
#view = #imvk.view<two_d>
#unused = #imvk.access<0, 0, 0, 0>
#color = #imvk.access<1024, 256, 16, 2>
#attachment = #imvk.attachment<color, clear, store, [0.8, 0.5, 0.2, 0.0], #format, #view, #unused, #color>
#read = #imvk.access<2048, 32, 8, 1>
#write = #imvk.access<2048, 64, 8, 1>
#descriptor = #imvk.descriptor<storage_image, 32, true, #format, #view, #read, #write>
#command = #imvk.command_binding<false, #format, #view, #read, #unused>
// CHECK: #imvk.attachment<color, clear, store
// CHECK: #imvk.command_binding<false
// CHECK: #imvk.descriptor<storage_image, 32, true
// CHECK: #imvk.view<any>
module attributes {test.attachment = #attachment, test.command = #command, test.descriptor = #descriptor, test.unconstrained = #imvk.view<any>} {}
