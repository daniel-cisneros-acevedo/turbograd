from __future__ import annotations

import re
from typing import Iterable

import torch
import torch.nn as nn


def freeze(self, patterns: Iterable[str] | None = None) -> None:
    """Freeze matching parameters (or all if patterns is None).

    Patterns are substring matches by default; prefix with 're:' for regex.
    """
    if patterns is None:
        for _, p in self.named_parameters():
            p.requires_grad_(False)
        return

    pats = list(patterns)
    for name, p in self.named_parameters():
        if _match_any(self, name, pats):
            p.requires_grad_(False)


def unfreeze(self, patterns: Iterable[str]) -> None:
    """Unfreeze parameters whose names match any of the provided patterns."""
    pats = list(patterns)
    for name, p in self.named_parameters():
        if _match_any(self, name, pats):
            p.requires_grad_(True)


def trainable_parameters(self):
    """Convenience: return only params with requires_grad=True."""
    return [p for p in self.parameters() if p.requires_grad]


def _match_any(self, name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if pat.startswith("re:"):
            if re.search(pat[3:], name):
                return True
        else:
            if pat in name:
                return True
    return False


def set_adaptation(self, component: str, **kwargs):
    """Set adaptation scalars, e.g. engine.set_adaptation("compressor", adapt_eta=0.96)."""
    comp = self.components[component]
    for name, value in kwargs.items():
        if not hasattr(comp, name):
            raise AttributeError(f"{component} has no attribute '{name}'")
        p = getattr(comp, name)
        if not isinstance(p, torch.nn.Parameter):
            raise TypeError(f"{component}.{name} is not a Parameter")
        with torch.no_grad():
            p.copy_(self._tensor(value))
