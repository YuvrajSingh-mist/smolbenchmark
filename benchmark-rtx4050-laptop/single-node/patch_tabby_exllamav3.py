#!/usr/bin/env python3
"""Optional wheel patches for local EXL3 experiments (not used in official 48-cell sweep).

Set EXLLAMAV3_TABBY_PATCHES=1 before benchmark preflight. Do not publish results that depend on:

- P1 — U16 trellis in 0xzknw LFM2.5-2.6B EXL3
- P2 — list alt_key for Ling EXL3 (forward still broken on 1.7.4)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def _exllamav3_root(venv_python: Path) -> Path:
    import subprocess

    # uv venvs symlink bin/python to a base interpreter — resolve site-packages via import.
    out = subprocess.check_output(
        [str(venv_python), "-c", "import exllamav3, pathlib; print(pathlib.Path(exllamav3.__file__).parent)"],
        text=True,
    ).strip()
    root = Path(out)
    if not root.is_dir():
        raise SystemExit(f"exllamav3 package not found (got {root})")
    return root


def patch_u16(root: Path) -> bool:
    path = root / "loader" / "safetensors.py"
    text = path.read_text()
    needle = 'elif dt == "U8": return torch.uint8, np.uint8, 1'
    # 0xzknw LFM2.5 trellis ships as U16; loader asserts int16 — same width, reinterpret.
    insert = 'elif dt == "U16": return torch.int16, np.int16, 2\n    ' + needle
    if 'elif dt == "U16": return torch.int16, np.int16, 2' in text:
        return False
    if 'elif dt == "U16": return torch.uint16, np.uint16, 2' in text:
        path.write_text(
            text.replace(
                'elif dt == "U16": return torch.uint16, np.uint16, 2',
                'elif dt == "U16": return torch.int16, np.int16, 2',
                1,
            )
        )
        return True
    if needle not in text:
        raise SystemExit(f"unexpected safetensors.py layout in {path}")
    path.write_text(text.replace(needle, insert, 1))
    return True


def patch_alt_key(root: Path) -> bool:
    path = root / "modules" / "linear.py"
    text = path.read_text()
    old = """        if self.alt_key:
            keys += [self.alt_key]"""
    new = """        if self.alt_key:
            if isinstance(self.alt_key, list):
                keys += self.alt_key
            else:
                keys += [self.alt_key]"""
    if new in text:
        return False
    if old not in text:
        raise SystemExit(f"unexpected linear.py layout in {path}")
    path.write_text(text.replace(old, new, 1))
    return True


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} /path/to/tabby/venv/bin/python", file=sys.stderr)
        return 2
    venv_python = Path(sys.argv[1])
    root = _exllamav3_root(venv_python)
    changed = []
    if patch_u16(root):
        changed.append("U16 dtype")
    if patch_alt_key(root):
        changed.append("alt_key list")
    if changed:
        print("patched exllamav3:", ", ".join(changed), f"({root})")
    else:
        print("exllamav3 already patched", f"({root})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())