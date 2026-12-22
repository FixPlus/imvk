import os
import lit.formats

config.name = "imvk-mlir"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.substitutions.extend([
    ("%imvk-opt", '"' + config.imvk_opt + '"'),
    ("%FileCheck", '"' + config.filecheck + '"'),
])
