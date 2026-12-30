"""Short names under which tables and figures label characteristics.

Read from ``config/characteristics.yaml``, which also holds the category, description and
source of each characteristic, so that a characteristic carries one name across every table
and figure. A characteristic without an entry is shown under its panel key.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import yaml

__all__ = ["CHARACTERISTIC_LABELS", "load_characteristics"]

CONFIG = Path(__file__).resolve().parents[1] / "config" / "characteristics.yaml"


def load_characteristics() -> Dict[str, dict]:
    """Panel key to its category, description, short name and source, in table order."""
    with open(CONFIG) as handle:
        return yaml.safe_load(handle)


CHARACTERISTIC_LABELS: Dict[str, str] = {
    key: entry["short"] for key, entry in load_characteristics().items()}
