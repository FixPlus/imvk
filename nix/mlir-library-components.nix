{
  mlirLibraries = [
    "MLIRAnalysis" "MLIRArithDialect" "MLIRAsmParser" "MLIRBytecodeOpInterface"
    "MLIRBytecodeReader" "MLIRBytecodeWriter" "MLIRCallInterfaces"
    "MLIRCastInterfaces" "MLIRControlFlowInterfaces" "MLIRDataLayoutInterfaces"
    "MLIRDebug" "MLIRDestinationStyleOpInterface" "MLIRDialect" "MLIRFuncDialect"
    "MLIRFunctionInterfaces" "MLIRIR" "MLIRIRDL" "MLIRInferIntRangeCommon"
    "MLIRInferIntRangeInterface" "MLIRInferTypeOpInterface" "MLIRLoopLikeInterface"
    "MLIRMemorySlotInterfaces" "MLIRObservers" "MLIROptLib" "MLIRPDLDialect"
    "MLIRPDLInterpDialect" "MLIRPDLToPDLInterp" "MLIRParser" "MLIRPass"
    "MLIRPluginsLib" "MLIRPresburger" "MLIRRewrite" "MLIRRewritePDL"
    "MLIRRuntimeVerifiableOpInterface" "MLIRShapedOpInterfaces"
    "MLIRSideEffectInterfaces" "MLIRSubsetOpInterface" "MLIRSupport"
    "MLIRTransformUtils" "MLIRTransforms" "MLIRUBDialect"
    "MLIRValueBoundsOpInterface" "MLIRViewLikeInterface"
  ];
  llvmLibraries = [
    "LLVMCore" "LLVMBinaryFormat" "LLVMDemangle" "LLVMRemarks" "LLVMSupport"
    "LLVMTargetParser" "LLVMBitstreamReader"
  ];
  extraComponents = [
    "llvm-headers" "mlir-headers" "cmake-exports" "mlir-cmake-exports"
  ];
}
