from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .component import Component


class ParamStore(nn.Module):
    """
    Unified container for scalar design/off-design values used by components.

    ParamStore provides a lightweight abstraction for managing scalar values
    stored as registered buffers

    It is used throughout the framework to store:
    - design-point reference values (e.g. PRdes, Wdes),
    - off-design scalars, and
    - placeholder values for design points that have not yet been configured.

    Binding Support
    ---------------
    ParamStore supports explicit binding of external tensor views via bind().
    When a state is bound, attribute access returns the bound value instead of
    the underlying buffer. This is used by Engine to connect solver state vectors
    to component states without copying, preserving gradient flow.
    """
    def __init__(self, owner: Optional["Component"] = None, dtype: Optional[torch.dtype] = None):
        # Set _bindings before super().__init__() to avoid __getattr__ issues
        # during nn.Module initialization. Using __dict__ directly bypasses
        # __setattr__ hooks.
        self.__dict__["_bindings"] = {}
        self.__dict__["_owner"] = owner
        self.__dict__["_dtype_override"] = dtype
        super().__init__()

    @property
    def _dtype(self) -> torch.dtype:
        """Get dtype from owner component, override, or default to float64."""
        if self._dtype_override is not None:
            return self._dtype_override
        owner = self.__dict__.get("_owner")
        if owner is not None and hasattr(owner, "_dtype"):
            return owner._dtype
        return torch.float64

    def _as_tensor(self, value: Any, device: Optional[torch.device] = None) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            t = value
        else:
            t = torch.tensor(value)
        t = t.to(dtype=self._dtype)
        if device is not None:
            t = t.to(device=device)
        return t

    # ------------------------------------------------------------------
    # Binding API (for solver state vector connection)
    # ------------------------------------------------------------------
    def bind(self, name: str, value: torch.Tensor) -> None:
        """
        Bind a state to an external tensor view.

        When bound, accessing self.<name> returns the bound value instead
        of the underlying buffer. Used by Engine to connect solver state
        vectors to component states, preserving gradient flow.
        """
        if not self.has(name):
            raise KeyError(f"Cannot bind unknown state '{name}'")

        if not isinstance(value, torch.Tensor):
            raise TypeError(f"bind() requires a Tensor, got {type(value).__name__}")

        # Get the underlying buffer/parameter to check dtype and device
        existing = self.get(name)

        if value.dtype != existing.dtype:
            raise TypeError(
                f"dtype mismatch for '{name}': "
                f"expected {existing.dtype}, got {value.dtype}"
            )

        if value.device != existing.device:
            raise TypeError(
                f"device mismatch for '{name}': "
                f"expected {existing.device}, got {value.device}"
            )

        self._bindings[name] = value

    def clear_bindings(self) -> None:
        """Clear all active bindings, reverting to underlying buffers."""
        self._bindings.clear()

    def is_bound(self, name: str) -> bool:
        """Check if a state is currently bound to an external value."""
        return name in self._bindings

    def __getattr__(self, name: str):
        # Check bindings first (takes precedence during solve)
        bindings = self.__dict__.get("_bindings")
        if bindings is not None and name in bindings:
            return bindings[name]
        # Fallback to nn.Module's standard behavior (buffers, parameters)
        return super().__getattr__(name)

    # ------------------------------------------------------------------
    # Standard storage API
    # ------------------------------------------------------------------
    def set_fixed(self, name: str, value: Any, device: Optional[torch.device] = None) -> None:
        t = self._as_tensor(value, device=device)
        # Overwrite if it existed as a Parameter or buffer
        if hasattr(self, name):
            delattr(self, name)
        self.register_buffer(name, t)

    def has(self, name: str) -> bool:
        return hasattr(self, name)

    def get(self, name: str) -> torch.Tensor:
        return getattr(self, name)

    def reg_scalar(
        self,
        name: str,
        value: Any | None,
        allow_none: bool = True,
        none_value: float = float("nan"),
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Register a scalar buffer. None values are stored as NaN by default."""
        if value is None:
            if not allow_none:
                raise ValueError(f"'{name}' cannot be None")
            value = none_value

        self.set_fixed(name, value, device=device)
        return self.get(name)
