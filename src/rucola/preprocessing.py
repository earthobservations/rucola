"""Pre-processing of station data before homogenization: outlier trimming and aggregation."""

from rucola._preprocessing import (
    compute_annual_means,
    compute_annual_totals,
    compute_monthly_means,
    compute_monthly_totals,
    winsorize_outliers,
)

__all__ = [
    "compute_annual_means",
    "compute_annual_totals",
    "compute_monthly_means",
    "compute_monthly_totals",
    "winsorize_outliers",
]
