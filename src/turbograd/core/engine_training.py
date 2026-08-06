from __future__ import annotations

import re
from typing import Iterable


def freeze(self, patterns: Iterable[str] | None = None) -> None:
    """Stop training the matching parameters (all of them if patterns is None).

    Patterns are substring matches on the dotted parameter name, so
    ``"compressor"`` holds a whole component fixed and ``"adapt_eta"`` holds
    one kind of trainable scalar fixed across every component that opted
    into one (see ``helpers.adaptive_map.AdaptiveMap`` - no component creates
    one on its own). Prefix with ``re:`` for a regex when a substring is too
    blunt.
    """
    if patterns is None:
        for _, parameter in self.named_parameters():
            parameter.requires_grad_(False)
        return

    patterns = list(patterns)
    for name, parameter in self.named_parameters():
        if _match_any(self, name, patterns):
            parameter.requires_grad_(False)


def unfreeze(self, patterns: Iterable[str]) -> None:
    """Resume training the parameters matching any of these patterns."""
    patterns = list(patterns)
    for name, parameter in self.named_parameters():
        if _match_any(self, name, patterns):
            parameter.requires_grad_(True)


def trainable_parameters(self):
    """The parameters an optimizer should be given, i.e. those still unfrozen."""
    return [p for p in self.parameters() if p.requires_grad]


def _match_any(self, name: str, patterns: list[str]) -> bool:
    for pattern in patterns:
        if pattern.startswith("re:"):
            if re.search(pattern[3:], name):
                return True
        else:
            if pattern in name:
                return True
    return False
