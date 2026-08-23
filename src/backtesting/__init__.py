"""
Backtesting module for advanced strategy validation and parameter optimization
"""

from src.utils.config import Config
from src.utils.logging_utils import get_logger

from .advanced_backtesting import (
    BacktestConfig,
    BacktestMode,
    BacktestResults,
    OptimizationMethod,
    Trade,
    create_backtest_config,
    create_parameter_grid,
    run_comprehensive_backtest,
)

__all__ = [
    "BacktestConfig",
    "BacktestResults",
    "BacktestMode",
    "OptimizationMethod",
    "Trade",
    "create_backtest_config",
    "create_parameter_grid",
    "run_comprehensive_backtest",
]
