"""Reading component maps, in either TurboGrad's own JSON format or the legacy `.map` format.

TurboGrad stores a map as JSON (`nc`, `beta`, `wc`, `eta`, plus `pr` or
`pr_min`/`pr_max`) or the legacy `.map` format the wider gas turbine world
uses. `read_map(path)` accepts either, converting a `.map` file to that
same shape.

A `.map` file is a title line, a Reynolds line, then named blocks
(`Mass Flow`, `Efficiency`, ...) of plain numbers. Each block starts with
a *magic number* whose integer part is the speed-line count plus one - the
only way to slice up the numbers that follow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: `.map` block heading -> the JSON key it becomes. Headings not listed here
#: are recognised as headings (so their data is skipped) but not carried over.
SECTION_NAMES = {
    "mass flow": "wc",
    "efficiency": "eta",
    "pressure ratio": "pr",
    "min pressure ratio": "pr_min",
    "max pressure ratio": "pr_max",
    "surge line": "surge",
}


def _section_key(line: str) -> Optional[str]:
    """The block this line opens, or None if it is data (or blank)."""
    stripped = line.strip()
    if not stripped:
        return None
    lower = stripped.lower()
    if lower in SECTION_NAMES:
        return SECTION_NAMES[lower]
    try:
        float(stripped.split()[0])
        return None  # starts with a number, so it is data
    except (ValueError, IndexError):
        return lower  # a heading we do not use; returned so its data is dropped


def _split_sections(lines: Sequence[str]) -> Dict[str, List[str]]:
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for line in lines[2:]:  # skip the title and Reynolds lines
        key = _section_key(line)
        if key is not None:
            current = key
            sections[current] = []
        elif current is not None and line.strip():
            sections[current].append(line.strip())
    return sections


def _parse_grid(tokens: Sequence[float]) -> Tuple[list, list, list]:
    """Unpack one block into `(nc, beta, table)`.

    Token order is `[magic, beta..., nc_0, row_0..., nc_1, row_1..., ...]`,
    with `int(magic) - 1` speed lines. The beta count then follows from how
    many tokens are left, which is the only way to recover it.
    """
    magic = tokens[0]
    n_nc = int(magic) - 1
    remaining = len(tokens) - 1
    if n_nc <= 0 or (remaining - n_nc) % (1 + n_nc) != 0:
        raise ValueError(
            f"cannot parse map block: magic={magic} implies {n_nc} speed lines, "
            f"which does not divide the {len(tokens)} tokens present"
        )
    n_beta = (remaining - n_nc) // (1 + n_nc)

    idx = 1
    beta = list(tokens[idx : idx + n_beta])
    idx += n_beta

    nc: List[float] = []
    table: List[list] = []
    for _ in range(n_nc):
        nc.append(tokens[idx])
        table.append(list(tokens[idx + 1 : idx + 1 + n_beta]))
        idx += 1 + n_beta

    return nc, beta, table


def _parse_surge(tokens: Sequence[float]) -> Tuple[list, list]:
    """Surge line: `[magic, wc..., 1.0, pr...]`."""
    n = (len(tokens) - 2) // 2
    return list(tokens[1 : 1 + n]), list(tokens[2 + n :])


def convert_map_file(path: str | Path) -> Dict[str, Any]:
    """Parse a legacy `.map` file into TurboGrad's JSON-shaped dict."""
    sections = _split_sections(Path(path).read_text().splitlines())

    result: Dict[str, Any] = {}
    nc_ref = beta_ref = None

    for key, data_lines in sections.items():
        tokens = [float(x) for line in data_lines for x in line.split()]
        if not tokens:
            continue

        if key == "surge":
            result["surge_wc"], result["surge_pr"] = _parse_surge(tokens)
            continue
        if key not in ("wc", "eta", "pr", "pr_min", "pr_max"):
            continue  # a heading we do not carry over

        nc, beta, table = _parse_grid(tokens)

        # A turbine's PR limits are usually one constant row; collapse it to a
        # scalar, which is what ComponentMap expects for pr_min/pr_max.
        if key in ("pr_min", "pr_max") and len(table) == 1:
            unique = set(round(v, 6) for v in table[0])
            if len(unique) == 1:
                result[key] = unique.pop()
                continue

        if nc_ref is None and key in ("wc", "eta", "pr"):
            nc_ref, beta_ref = nc, beta

        result[key] = table

    if nc_ref is None:
        raise ValueError(f"{path}: no Mass Flow / Efficiency / Pressure Ratio block found")

    result["nc"] = nc_ref
    result["beta"] = beta_ref
    return result


def read_map(path: str | Path) -> Dict[str, Any]:
    """Load a component map, converting from `.map` if needed."""
    path = Path(path)
    if path.suffix.lower() == ".map":
        return convert_map_file(path)
    return json.loads(path.read_text())
