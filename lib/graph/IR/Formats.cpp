#include "imvk/graph/IR/ImvkAttrs.hpp"
#include <map>
#include <mlir/IR/DialectImplementation.h>
#include <string>

namespace imvk::ir {
namespace {
const FormatInfo formats[] = {
#define IMVK_FORMAT(VALUE, NAME, DESCRIPTION) {VALUE, NAME, DESCRIPTION},
#define IMVK_FORMAT_ALIAS(VALUE, NAME) {VALUE, NAME, {}},
#include "FormatRegistry.inc"
#undef IMVK_FORMAT_ALIAS
#undef IMVK_FORMAT
};

// Normalize whitespace, integer spelling and qualifier order before looking up
// an exact registered format. Membership also verifies channel widths, numeric
// interpretations, field order, padding, compression and plane combinations.
mlir::ParseResult parseDescription(mlir::AsmParser &parser, std::string &text,
                                   bool inPlane = false, bool opened = false) {
  if (!opened && parser.parseLess())
    return mlir::failure();
  if (!inPlane && mlir::succeeded(parser.parseOptionalKeyword("undefined"))) {
    text = "<undefined>";
    return parser.parseGreater();
  }
  text = "<";
  bool first = true;
  do {
    if (!first)
      text += ", ";
    first = false;
    llvm::StringRef channel;
    if (parser.parseKeyword(&channel))
      return mlir::failure();
    if (channel == "plane") {
      if (inPlane)
        return parser.emitError(parser.getCurrentLocation(),
                                "format planes cannot be nested");
      std::string plane;
      if (parseDescription(parser, plane, true))
        return mlir::failure();
      text += "plane" + plane;
    } else {
      llvm::StringRef numeric;
      if (parser.parseColon() || parser.parseKeyword(&numeric))
        return mlir::failure();
      text += channel.str() + ": " + numeric.str();
    }
  } while (mlir::succeeded(parser.parseOptionalComma()));

  std::map<std::string, std::string> options;
  if (mlir::succeeded(parser.parseOptionalVerticalBar())) {
    do {
      auto location = parser.getCurrentLocation();
      llvm::StringRef option;
      if (parser.parseKeyword(&option) || parser.parseEqual())
        return mlir::failure();
      if ((inPlane && (option == "block" || option == "compression")) ||
          (!inPlane && option == "subsample"))
        return parser.emitError(
                   location, "format qualifier is not valid in this context: ")
               << option;
      std::string value;
      if (option == "pack") {
        uint32_t bits;
        if (parser.parseInteger(bits))
          return mlir::failure();
        value = std::to_string(bits);
      } else if (option == "compression") {
        llvm::StringRef scheme;
        if (parser.parseKeyword(&scheme))
          return mlir::failure();
        value = scheme.str();
      } else if (option == "block" || option == "subsample") {
        if (parser.parseLSquare())
          return mlir::failure();
        value = "[";
        unsigned count = option == "block" ? 3 : 2;
        for (unsigned i = 0; i != count; ++i) {
          uint32_t size;
          if ((i && parser.parseComma()) || parser.parseInteger(size))
            return mlir::failure();
          if (!size)
            return parser.emitError(location,
                                    "format dimensions must be positive");
          value += (i ? ", " : "") + std::to_string(size);
        }
        value += "]";
        if (parser.parseRSquare())
          return mlir::failure();
      } else {
        return parser.emitError(location, "unknown format qualifier '")
               << option << "'";
      }
      if (!options.emplace(option.str(), value).second)
        return parser.emitError(location, "duplicate format qualifier '")
               << option << "'";
    } while (mlir::succeeded(parser.parseOptionalComma()));
  }
  if (parser.parseGreater())
    return mlir::failure();

  // Explicit default dimensions and fixed compression block extents are
  // accepted but omitted from the canonical spelling.
  if (auto it = options.find("subsample");
      it != options.end() && it->second == "[1, 1]")
    options.erase(it);
  if (auto it = options.find("block"); it != options.end()) {
    auto scheme = options.find("compression");
    bool fixed = scheme != options.end() && scheme->second != "astc";
    if ((scheme == options.end() && it->second == "[1, 1, 1]") ||
        (fixed && it->second == "[4, 4, 1]"))
      options.erase(it);
  }
  first = true;
  for (const auto &[key, value] : options) {
    text += first ? " | " : ", ";
    first = false;
    text += key + " = " + value;
  }
  text += ">";
  return mlir::success();
}
} // namespace

llvm::ArrayRef<FormatInfo> formatRegistry() { return formats; }
std::optional<uint32_t> formatFromName(llvm::StringRef name) {
  for (const auto &format : formats)
    if (format.name == name)
      return format.value;
  return std::nullopt;
}
llvm::StringRef formatName(uint32_t value) {
  for (const auto &format : formats)
    if (format.value == value)
      return format.name;
  return {};
}
llvm::StringRef formatDescription(uint32_t value) {
  for (const auto &format : formats)
    if (format.value == value && !format.description.empty())
      return format.description;
  return {};
}

mlir::Attribute FormatAttr::parse(mlir::AsmParser &parser, mlir::Type) {
  auto location = parser.getCurrentLocation();
  // Attribute-only enum spelling keeps folded vendor constants serializable.
  if (parser.parseLess())
    return {};
  std::string name;
  if (mlir::succeeded(parser.parseOptionalString(&name))) {
    if (parser.parseGreater())
      return {};
    auto value = formatFromName(name);
    if (!value) {
      parser.emitError(location, "unknown Vulkan format enum name '")
          << name << "'";
      return {};
    }
    return get(parser.getContext(), *value);
  }
  std::string description;
  if (parseDescription(parser, description, false, true))
    return {};
  std::optional<uint32_t> value;
  for (const auto &format : formats) {
    if (format.description != description)
      continue;
    if (value && *value != format.value) {
      parser.emitError(location, "ambiguous Vulkan format description");
      return {};
    }
    value = format.value;
  }
  if (value)
    return get(parser.getContext(), *value);
  parser.emitError(location, "no registered Vulkan format matches description ")
      << description;
  return {};
}

void FormatAttr::print(mlir::AsmPrinter &printer) const {
  if (auto description = formatDescription(getValue()); !description.empty())
    printer << description;
  else
    printer << "<\"" << formatName(getValue()) << "\">";
}

mlir::LogicalResult
FormatAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                   uint32_t value) {
  if (formatName(value).empty())
    return emitError() << "unknown Vulkan format identity";
  return mlir::success();
}
} // namespace imvk::ir
