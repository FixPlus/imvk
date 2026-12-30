#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/IR/ImvkDialect.hpp"
#include <llvm/ADT/StringSet.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <stdexcept>
#include <utility>

namespace imvk::ir {
GraphBuilder::GraphBuilder(mlir::MLIRContext &context, llvm::StringRef name)
    : m_builder(&context),
      m_module(mlir::ModuleOp::create(m_builder.getUnknownLoc())),
      m_location(m_builder.getUnknownLoc()) {
  context.getOrLoadDialect<ImvkDialect>();
  m_module->getOperation()->setAttr(
      "imvk.ir_version",
      m_builder.getI32IntegerAttr(ImvkDialect::getIRVersion()));
  m_entry = mlir::func::FuncOp::create(m_location, name,
                                       m_builder.getFunctionType({}, {}));
  m_entry->setAttr("imvk.entry", m_builder.getUnitAttr());
  m_module->push_back(m_entry);
  auto *block = m_entry.addEntryBlock();
  m_builder.setInsertionPointToEnd(block);
  auto end = m_builder.create<mlir::func::ReturnOp>(m_location);
  m_builder.setInsertionPoint(end);
}
mlir::OwningOpRef<mlir::ModuleOp> GraphBuilder::takeModule() {
  m_builder.clearInsertionPoint();
  m_entry = {};
  return std::move(m_module);
}
mlir::VectorType GraphBuilder::extentType() const {
  return mlir::VectorType::get(
      {3}, mlir::IntegerType::get(m_builder.getContext(), 32));
}
mlir::Value GraphBuilder::integer(uint64_t value) {
  return m_builder.create<mlir::arith::ConstantOp>(
      m_location,
      mlir::IntegerAttr::get(m_builder.getI64Type(), llvm::APInt(64, value)));
}
mlir::Value GraphBuilder::kind(ImageKind value) {
  return m_builder.create<mlir::arith::ConstantOp>(
      m_location, m_builder.getI32IntegerAttr(static_cast<uint32_t>(value)));
}
mlir::Value GraphBuilder::format(uint32_t value) {
  if (formatName(value).empty())
    throw std::invalid_argument("unknown Vulkan format identity");
  if (formatDescription(value).empty())
    return formatExplicit(formatName(value));
  return m_builder.create<FormatOp>(
      m_location, FormatType::get(m_builder.getContext()),
      FormatAttr::get(m_builder.getContext(), value));
}
mlir::Value GraphBuilder::formatExplicit(llvm::StringRef name) {
  if (!formatFromName(name))
    throw std::invalid_argument("unknown Vulkan format enum name");
  return m_builder.create<FormatExplicitOp>(
      m_location, FormatType::get(m_builder.getContext()), name);
}
ExtentValue GraphBuilder::extent(std::array<uint32_t, 3> values,
                                 std::optional<ImageKind> imageKind) {
  llvm::SmallVector<llvm::APInt, 3> components;
  for (auto value : values)
    components.emplace_back(32, value);
  auto value = m_builder.create<mlir::arith::ConstantOp>(
      m_location, mlir::DenseIntElementsAttr::get(extentType(), components));
  auto inferred = values[2] > 1   ? ImageKind::threeD
                  : values[1] > 1 ? ImageKind::twoD
                                  : ImageKind::oneD;
  return {value, kind(imageKind.value_or(inferred))};
}
ExtentValue GraphBuilder::screenExtent() {
  return {m_builder.create<ScreenExtentOp>(m_location, extentType()),
          kind(ImageKind::twoD)};
}
ExtentValue GraphBuilder::halfExtent(ExtentValue value) {
  return {m_builder.create<HalfExtentOp>(m_location, extentType(),
                                         value.components),
          value.kind};
}
ExtentValue GraphBuilder::imageExtent(mlir::Value image) {
  return {
      m_builder.create<ImageExtentOp>(m_location, extentType(), image),
      m_builder.create<ImageKindOp>(m_location, m_builder.getI32Type(), image)};
}
mlir::Value GraphBuilder::makeImage(ExtentValue extent, mlir::Value format,
                                    mlir::Value layers, mlir::Value mips) {
  if (!layers)
    layers = integer(1);
  if (!mips)
    mips = integer(1);
  return m_builder.create<MakeImageOp>(
      m_location, ImageType::get(m_builder.getContext()), extent.components,
      format, layers, mips, extent.kind);
}
mlir::Value GraphBuilder::readbackImage(mlir::Value image) {
  return m_builder.create<ReadbackImageOp>(
      m_location, ReadbackType::get(m_builder.getContext()), image);
}
mlir::Value GraphBuilder::cloneImage(mlir::Value image) {
  return m_builder.create<CloneImageOp>(m_location, image.getType(), image);
}
mlir::Value GraphBuilder::copyImage(mlir::Value source,
                                    mlir::Value destination) {
  return m_builder.create<CopyImageOp>(m_location, destination.getType(),
                                       source, destination);
}
mlir::Value GraphBuilder::resizeImage(mlir::Value image, ExtentValue extent) {
  return m_builder.create<ResizeImageOp>(m_location, image.getType(), image,
                                         extent.components, extent.kind);
}
mlir::Value GraphBuilder::convertFormat(mlir::Value image, mlir::Value format) {
  return m_builder.create<ConvertFormatOp>(m_location, image.getType(), image,
                                           format);
}
mlir::Value GraphBuilder::convertResizeImage(mlir::Value image,
                                             ExtentValue extent,
                                             mlir::Value format) {
  return m_builder.create<ConvertResizeImageOp>(m_location, image.getType(),
                                                image, extent.components,
                                                format, extent.kind);
}
mlir::Value GraphBuilder::assumeCompatibleFormat(mlir::Value image) {
  return m_builder.create<AssumeCompatibleFormatOp>(m_location, image.getType(),
                                                    image);
}
mlir::Value GraphBuilder::assumeCompatibleExtents(mlir::Value image) {
  return m_builder.create<AssumeCompatibleExtentsOp>(m_location,
                                                     image.getType(), image);
}
mlir::Value GraphBuilder::barrier(mlir::Value image, uint32_t oldLayout,
                                  uint32_t newLayout) {
  return barrier(mlir::ValueRange{image}, {static_cast<int32_t>(oldLayout)},
                 {static_cast<int32_t>(newLayout)})[0];
}
mlir::ResultRange GraphBuilder::barrier(mlir::ValueRange images,
                                        llvm::ArrayRef<int32_t> oldLayouts,
                                        llvm::ArrayRef<int32_t> newLayouts) {
  return m_builder
      .create<BarrierOp>(m_location, images.getTypes(), images,
                         m_builder.getDenseI32ArrayAttr(oldLayouts),
                         m_builder.getDenseI32ArrayAttr(newLayouts),
                         mlir::ArrayAttr{}, mlir::ArrayAttr{})
      .getResults();
}

mlir::FailureOr<ExternOp>
GraphBuilder::declareWorkload(llvm::StringRef name,
                              const WorkloadContract &contract) {
  if (name.empty())
    return mlir::emitError(m_location, "workload name must not be empty"),
           mlir::failure();
  if (auto error = invalidContract(contract))
    return mlir::emitError(m_location, *error), mlir::failure();
  if (auto *existing = mlir::SymbolTable::lookupSymbolIn(*m_module, name)) {
    if (auto declaration = mlir::dyn_cast<ExternOp>(existing)) {
      auto previous = readContract(declaration);
      if (mlir::succeeded(previous) && *previous == contract)
        return declaration;
    }
    auto diagnostic =
        mlir::emitError(m_location, "conflicting workload declaration ");
    diagnostic << name;
    diagnostic.attachNote(existing->getLoc()) << "symbol declared here";
    return mlir::failure();
  }
  mlir::OpBuilder::InsertionGuard guard(m_builder);
  m_builder.setInsertionPoint(m_entry);
  mlir::OperationState state(m_location, ExternOp::getOperationName());
  state.addAttribute("sym_name", m_builder.getStringAttr(name));
  state.addAttribute("function_type", mlir::TypeAttr::get(contractType(
                                          m_builder.getContext(), contract)));
  state.addAttribute("kind",
                     m_builder.getStringAttr(workloadKindName(contract.kind)));
  state.addAttribute("bindings",
                     contractBindings(m_builder.getContext(), contract));
  state.addAttribute("result_bindings",
                     m_builder.getDenseI32ArrayAttr(contract.resultBindings));
  return mlir::cast<ExternOp>(m_builder.create(state));
}

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
GraphBuilder::call(ExternOp declaration, mlir::ValueRange operands) {
  if (declaration->getParentOp() != m_module->getOperation() ||
      !llvm::equal(declaration.getFunctionType().getInputs(),
                   operands.getTypes()))
    return mlir::emitError(
               m_location,
               "workload arguments must match a declaration in this module"),
           mlir::failure();
  auto contract = readContract(declaration);
  if (mlir::failed(contract))
    return mlir::failure();
  llvm::StringRef name;
  switch (contract->kind) {
  case WorkloadKind::host:
    name = HostCallOp::getOperationName();
    break;
  case WorkloadKind::render:
    name = RenderPassOp::getOperationName();
    break;
  case WorkloadKind::compute:
    name = ComputePassOp::getOperationName();
    break;
  case WorkloadKind::command:
    name = CommandCallOp::getOperationName();
    break;
  }
  mlir::OperationState state(m_location, name);
  state.addOperands(operands);
  state.addTypes(declaration.getFunctionType().getResults());
  state.addAttribute(
      "callee", mlir::FlatSymbolRefAttr::get(declaration.getSymNameAttr()));
  auto *call = m_builder.create(state);
  return llvm::SmallVector<mlir::Value>(call->result_begin(),
                                        call->result_end());
}

mlir::LogicalResult
GraphBuilder::setOutputs(llvm::ArrayRef<NamedOutput> outputs) {
  llvm::StringSet<> names;
  bool presented = false;
  llvm::SmallVector<mlir::Value> values;
  llvm::SmallVector<mlir::Type> types;
  llvm::SmallVector<mlir::Attribute> attributes;
  for (auto output : outputs) {
    if (output.name.empty() || !names.insert(output.name).second ||
        !output.image || !mlir::isa<ImageType>(output.image.getType()) ||
        output.image.getParentRegion() != &m_entry.getBody())
      return mlir::emitError(
          m_location,
          "outputs require unique names and image values from this entry");
    if (output.presented && std::exchange(presented, true))
      return mlir::emitError(m_location,
                             "an entry may present at most one result");
    values.push_back(output.image);
    types.push_back(output.image.getType());
    llvm::SmallVector<mlir::NamedAttribute> resultAttrs{m_builder.getNamedAttr(
        "imvk.export_name", m_builder.getStringAttr(output.name))};
    if (output.presented)
      resultAttrs.push_back(
          m_builder.getNamedAttr("imvk.presented", m_builder.getUnitAttr()));
    attributes.push_back(m_builder.getDictionaryAttr(resultAttrs));
  }
  m_entry.setFunctionType(m_builder.getFunctionType({}, types));
  m_entry.setResAttrsAttr(m_builder.getArrayAttr(attributes));
  m_entry.getBody().front().getTerminator()->setOperands(values);
  return mlir::success();
}
} // namespace imvk::ir
