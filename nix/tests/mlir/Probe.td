include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def ImvkProbeDialect : Dialect {
  let name = "imvk_probe";
  let cppNamespace = "::imvk::probe";
}

// Representative ODS generation, verification, parsing and linking only.
// This dependency probe is deliberately separate from the production dialect.
def ImvkProbeConstant : Op<ImvkProbeDialect, "constant", [Pure]> {
  let arguments = (ins I64Attr:$value);
  let results = (outs I64:$result);
  let assemblyFormat = "$value attr-dict";
  let hasVerifier = 1;
}
