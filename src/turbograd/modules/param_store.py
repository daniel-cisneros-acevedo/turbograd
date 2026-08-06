from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .component import Component


class ParamStore(nn.Module):
    """A named bag of scalars on a component: `component.design.PRdes` and friends.

    Values live as registered buffers, so `.to(device)` and `state_dict()`
    move them with the engine for free.

    The interesting part is binding. During a solve the engine has one flat
    state vector, and each component needs to see its own slice of it as a
    plain attribute. `bind()` makes `self.<name>` return a view into that
    vector instead of the stored buffer - no copying, and the autograd graph
    stays connected from the state vector through to the residuals, which is
    what the IFT gradient correction depends on.
    """
    def __init__(self, owner: Optional["Component"] = None, dtype: Optional[torch.dtype] = None):
        # Written through __dict__ before super().__init__() on purpose:
        # nn.Module's own setup triggers __getattr__, which reads _bindings.
        # Anything not already present at that moment recurses.
        self.__dict__["_bindings"] = {}
        self.__dict__["_owner"] = owner
        self.__dict__["_dtype_override"] = dtype
        super().__init__()

    @property
    def _dtype(self) -> torch.dtype:
        """The owning component's dtype, so a store never pins one of its own."""
        if self._dtype_override is not None:
            return self._dtype_override
        owner = self.__dict__.get("_owner")
        if owner is not None and hasattr(owner, "_dtype"):
            return owner._dtype
        return torch.float64

    def _as_tensor(self, value: Any, device: Optional[torch.device] = None) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            tensor = value
        else:
            tensor = torch.tensor(value, dtype=self._dtype)
        tensor = tensor.to(dtype=self._dtype)
        if device is not None:
            tensor = tensor.to(device=device)
        return tensor

    def bind(self, name: str, value: torch.Tensor) -> None:
        """Point `self.<name>` at a slice of the solver's state vector.

        Checked version, used once per solve setup. The hot path uses
        `bind_unchecked`.
        """
        if not self.has(name):
            raise KeyError(f"Cannot bind unknown state '{name}'")

        if not isinstance(value, torch.Tensor):
            raise TypeError(f"bind() requires a Tensor, got {type(value).__name__}")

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

    def bind_unchecked(self, name: str, value: torch.Tensor) -> None:
        """Bind with no validation, for the Newton hot path.

        This runs once per state per Jacobian column per iteration - thousands
        of times a solve. `compile()` already proved every state buffer matches
        the engine's dtype and device, and nothing during a solve can change
        that, so the checks in `bind()` would only cost time.
        """
        self._bindings[name] = value

    def clear_bindings(self) -> None:
        """Go back to the stored buffers. Call after a solve."""
        self._bindings.clear()

    def is_bound(self, name: str) -> bool:
        return name in self._bindings

    def __getattr__(self, name: str):
        # Bindings shadow buffers, so a component's forward() reads the
        # solver's current iterate without knowing a solve is in progress.
        bindings = self.__dict__.get("_bindings")
        if bindings is not None and name in bindings:
            return bindings[name]
        return super().__getattr__(name)

    def set_fixed(self, name: str, value: Any, device: Optional[torch.device] = None) -> None:
        """Store a scalar, replacing any existing entry of the same name."""
        tensor = self._as_tensor(value, device=device)
        # register_buffer refuses to overwrite, so drop the old one first.
        if hasattr(self, name):
            delattr(self, name)
        self.register_buffer(name, tensor)

    def has(self, name: str) -> bool:
        return name in self._buffers or name in self._parameters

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
        """Declare a scalar, defaulting to NaN when its value is not known yet.

        NaN rather than zero on purpose: a derived design value is meaningless
        until `forward_design()` computes it, and NaN makes using one early
        fail loudly instead of quietly producing a plausible wrong number.
        The `_check_design_ready()` methods test for exactly this.
        """
        if value is None:
            if not allow_none:
                raise ValueError(f"'{name}' cannot be None")
            value = none_value

        self.set_fixed(name, value, device=device)
        return self.get(name)
