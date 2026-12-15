"""Run a coding agent as an automated model search, and test whether what it finds holds up."""

from autoresearch.study import Cases, Metric, Study, absolute_error, brier, log_loss, squared_error

__all__ = ["Cases", "Metric", "Study", "absolute_error", "brier", "log_loss", "squared_error"]
