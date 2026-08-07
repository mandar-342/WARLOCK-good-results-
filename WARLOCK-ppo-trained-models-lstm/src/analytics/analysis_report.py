from __future__ import annotations

from src.analytics.record import EvaluationRecord
from src.analytics.action_analysis import ActionAnalyzer
from src.analytics.reward_analysis import RewardAnalyzer
from src.analytics.trade_analysis import TradeAnalyzer


class AnalysisReport:
    """
    Combines all policy analyzers into one structured report.

    This class performs no plotting or file I/O.
    It simply aggregates all analysis results into a single dictionary.
    """

    def __init__(
        self,
        evaluation_records: list[EvaluationRecord],
    ) -> None:

        self._records = evaluation_records

    def generate(
        self,
    ) -> dict:

        reward = RewardAnalyzer(
            self._records
        ).summary()

        trade = TradeAnalyzer(
            self._records
        ).summary()

        action = ActionAnalyzer(
            self._records
        ).summary()

        return {
            "reward": reward,
            "trade": trade,
            "action": action,
        }