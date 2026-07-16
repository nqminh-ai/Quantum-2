"""Proper scoring rules và kiểm định so sánh dự báo."""

from .rules import crps_gaussian, crps_sample

__all__ = ["crps_gaussian", "crps_sample"]
