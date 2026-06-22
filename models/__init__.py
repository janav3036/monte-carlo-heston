from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class HestonParams:
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float

    def feller_satisfied(self) -> bool:
        return 2 * self.kappa * self.theta > self.sigma**2

    def feller_violation(self) -> float:
        return self.sigma**2 - 2 * self.kappa * self.theta


@dataclass
class MarketData:
    S: float
    r: float
    q: float
    strikes: np.ndarray
    expiries: np.ndarray
    market_ivs: np.ndarray
    snapshot_date: Optional[str] = field(default=None)
    source: Optional[str] = field(default="NSE")
