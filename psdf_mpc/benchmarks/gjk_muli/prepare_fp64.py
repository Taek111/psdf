"""Generate an isolated double-precision port of the pinned float-only Muli source."""
from pathlib import Path
import re
import shutil
import sys


def promote(text):
    text = re.sub(r"\bfloat\b", "double", text)
    text = re.sub(r"\bFLT_(MAX|EPSILON)\b", r"DBL_\1", text)
    text = re.sub(r"(?<=\d)f\b", "", text)
    return re.sub(
        r"\b(acos|asin|atan2?|cos|floor|fmax|fmin|log|round|sin|sqrt|tan|trunc)f\b",
        r"std::\1", text,
    )


if __name__ == "__main__":
    src, dest = map(Path, sys.argv[1:])
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "LICENSE.txt", dest / "LICENSE.txt")
    for pattern in ("include/muli/*.h", "src/*/*.cpp"):
        for path in src.glob(pattern):
            out = dest / path.relative_to(src)
            code = promote(path.read_text())
            if not out.exists() or out.read_text() != code:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(code)
