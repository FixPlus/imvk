"""Generate CTest registrations with paths relative to a copied Windows bundle."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
tests = sorted((root / "bin").glob("imvk_graph_*_tests.exe"))
if len(tests) != 7:
    raise SystemExit(f"Expected seven graph tests, found {len(tests)}")
with (root / "CTestTestfile.cmake").open("w", newline="\n") as out:
    for test in tests:
        out.write(f'add_test({test.stem} "${{CMAKE_CURRENT_LIST_DIR}}/bin/{test.name}")\n')
