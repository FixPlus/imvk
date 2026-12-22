#pragma once

// Include GoogleTest before platform Vulkan headers: Xlib defines Bool/None
// macros that otherwise collide with GoogleTest declarations on Linux.
#include <gtest/gtest.h>
