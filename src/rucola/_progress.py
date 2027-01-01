"""The optional progress bar."""

from __future__ import annotations

import warnings
from typing import Any


def progress_bar(show: bool, *, stacklevel: int = 3, **options: Any) -> Any:  # noqa: ANN401, FBT001
    """Return a ``tqdm`` bar, or None if none is wanted or ``tqdm`` is not installed.

    ``stacklevel`` is that of the warning; 3 points to the caller of the caller.
    """
    if not show:
        return None
    try:
        from tqdm import tqdm  # noqa: PLC0415
    except ImportError:
        warnings.warn("tqdm is not installed; install it with: pip install rucola[tqdm]", stacklevel=stacklevel)
        return None
    return tqdm(leave=True, **options)
