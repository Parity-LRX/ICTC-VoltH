from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

L_LABELS = {"S": 0, "P": 1, "D": 2, "F": 3, "G": 4, "H": 5}


def parse_orbital_shell_counts(path: Path) -> Dict[int, int]:
    text = path.read_text(errors="ignore")
    counts: Dict[int, int] = {}
    for label, l in L_LABELS.items():
        pattern = rf"Number\s+of\s+{label}orbital\s*-->\s*([0-9]+)"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            counts[l] = int(match.group(1))
    if not counts:
        raise ValueError(f"Could not parse orbital shell counts from {path}")
    return counts


def abacus_m_order(l: int) -> List[int]:
    order = [0]
    for m in range(1, int(l) + 1):
        order.extend([m, -m])
    return order
