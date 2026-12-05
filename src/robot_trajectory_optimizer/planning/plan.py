from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plan:
    points: np.ndarray | None
    status: str
    seconds: float
    mip_gap: float | None = None
