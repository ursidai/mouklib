"""Independent exact-integer check of every Rust grid mantissa and interval."""
import re
from pathlib import Path

data = (Path(__file__).resolve().parents[1] / "src/histogram/edges.rs").read_text()
powers = [int(x, 16) for x in re.findall(r"0x[0-9a-f]{16}", data)]
assert len(powers) == 256
for i, m in enumerate(powers):
    assert m**256 <= 1 << (63 * 256 + i) < (m + 1) ** 256

# For an inclusive integer bin [a, b], the worst ratio b/a cannot exceed
# the geometric ratio 2^(1/width). Raise to width to check without floats.
checked = 0
for scale in range(9):
    width = 1 << scale
    last = 0
    for j in range(64 * width + 1):
        e, k = divmod(j, width)
        b = powers[k * 256 // width] >> (63 - e) if e < 64 else (1 << 64) - 1
        if b != last:
            assert b**width <= 2 * (last + 1) ** width
            checked += 1
            last = b
    assert last == (1 << 64) - 1
print(f"{len(powers)} mantissas and {checked} positive intervals verified")
