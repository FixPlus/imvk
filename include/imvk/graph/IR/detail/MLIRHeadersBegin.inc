// Intentionally repeatable: protect LLVM/MLIR's `interface` identifiers from
// Windows COM and X11 headers without changing the caller's macro environment.
#pragma push_macro("interface")
#pragma push_macro("None")
#pragma push_macro("Success")
#pragma push_macro("DestroyAll")
#pragma push_macro("Status")
#pragma push_macro("Bool")
#undef interface
#undef None
#undef Success
#undef DestroyAll
#undef Status
#undef Bool
