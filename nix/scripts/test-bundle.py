"""Generate CTest registrations with paths relative to a copied Windows bundle."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
tests = sorted((root / "bin").glob("imvk_*_tests.exe"))
if not tests:
    raise SystemExit("No test executables found")
with (root / "CTestTestfile.cmake").open("w", newline="\n") as out:
    for test in tests:
        out.write(f'add_test({test.stem} "bin/{test.name}")\n')
        labels = "gpu;validation" if test.stem == "imvk_gpu_tests" else (
            "cpu;base" if test.stem.startswith("imvk_base_") else (
            "cpu;mlir" if test.stem.startswith("imvk_mlir_") else "cpu;graph"))
        out.write(f'set_tests_properties({test.stem} PROPERTIES TIMEOUT 60 LABELS "{labels}")\n')
    if any(test.stem.startswith("imvk_mlir_") for test in tests):
        for required in ("bin/imvk-opt.exe", "bin/FileCheck.exe", "share/imvk/lit/lit.py", "share/imvk/mlir-tests/lit.cfg.py"):
            if not (root / required).is_file():
                raise SystemExit(f"Incomplete MLIR text-test bundle: {required}")
        (root / "lit.site.cfg.py").write_text('''import os
root = os.path.dirname(__file__)
config.imvk_opt = os.path.join(root, "bin", "imvk-opt.exe")
config.filecheck = os.path.join(root, "bin", "FileCheck.exe")
config.test_exec_root = os.path.join(root, "lit-output")
lit_config.load_config(config, os.path.join(root, "share", "imvk", "mlir-tests", "lit.cfg.py"))
''')
        # CTest runs each test in this test file's directory. Its script
        # interpreter does not define CMAKE_CURRENT_LIST_DIR for arguments.
        out.write('add_test(imvk_mlir_text python "share/imvk/lit/lit.py" -v .)\n')
        out.write('set_tests_properties(imvk_mlir_text PROPERTIES TIMEOUT 120 LABELS "cpu;mlir;text")\n')
