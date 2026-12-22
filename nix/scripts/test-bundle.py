"""Generate CTest registrations with paths relative to a copied Windows bundle."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
tests = sorted((root / "bin").glob("imvk_*_tests.exe"))
if not tests:
    raise SystemExit("No test executables found")
with (root / "CTestTestfile.cmake").open("w", newline="\n") as out:
    for test in tests:
        out.write(f'add_test({test.stem} "${{CMAKE_CURRENT_LIST_DIR}}/bin/{test.name}")\n')
        labels = "gpu;validation" if test.stem == "imvk_gpu_tests" else (
            "cpu;base" if test.stem.startswith("imvk_base_") else "cpu;graph")
        out.write(f'set_tests_properties({test.stem} PROPERTIES TIMEOUT 60 LABELS "{labels}")\n')
