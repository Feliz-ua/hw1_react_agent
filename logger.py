"""Логування повної траєкторії виконання LangGraph-агента у JSON-файл."""

from datetime import datetime, timezone
import json
import time
from typing import Any, Optional


class TrajectoryLogger:
    """Збирає покрокову траєкторію виконання вузлів графа та зберігає її у JSON."""

    def __init__(self, max_text_len: int = 500) -> None:
        self.max_text_len = max_text_len
        self.steps: list[dict[str, Any]] = []
        self.start_time: float = time.monotonic()

    def reset(self) -> None:
        """Очищає траєкторію та скидає таймер перед новим запуском."""
        self.steps.clear()
        self.start_time = time.monotonic()

    def _truncate(self, text: Any) -> str:
        """Перетворює значення на рядок і обмежує довжину до max_text_len символів."""
        text_str = str(text)
        if len(text_str) > self.max_text_len:
            return text_str[: self.max_text_len] + "..."
        return text_str

    def log_step(
        self,
        step_number: int,
        node_name: str,
        input_data: Any,
        output_data: Any,
        tool_calls: Optional[list[Any]] = None,
        duration_ms: int = 0,
    ) -> None:
        """Додає один крок виконання вузла до траєкторії."""
        self.steps.append(
            {
                "step_number": step_number,
                "node_name": node_name,
                "input": self._truncate(input_data),
                "output": self._truncate(output_data),
                "tool_calls": tool_calls or [],
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                "duration_ms": duration_ms,
                "elapsed_ms": int((time.monotonic() - self.start_time) * 1000),
            }
        )

    def to_dict(self, query: str = "", stop_reason: str = "completed") -> dict[str, Any]:
        """Формує підсумкову структуру траєкторії для збереження у JSON."""
        return {
            "query": query,
            "stop_reason": stop_reason,
            "total_steps": len(self.steps),
            "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
            "trajectory": self.steps,
        }

    def save(self, filepath: str, query: str = "", stop_reason: str = "completed") -> None:
        """Зберігає траєкторію у JSON-файл із коректним кодуванням кирилиці."""
        data = self.to_dict(query=query, stop_reason=stop_reason)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[LOGGER] Траєкторію збережено у '{filepath}' ({len(self.steps)} записів)")


if __name__ == "__main__":
    # Швидкий тест логера з тестовим файлом
    logger = TrajectoryLogger()
    logger.log_step(
        step_number=1,
        node_name="agent",
        input_data="Скільки згенерують панелі 5 кВт у липні?",
        output_data="Виклик інструменту get_solar_forecast_mykolaiv",
        tool_calls=[{"name": "get_solar_forecast_mykolaiv", "args": {"panel_power_kw": 5.0, "month": "липень"}}],
        duration_ms=850,
    )
    logger.log_step(
        step_number=2,
        node_name="tools",
        input_data="get_solar_forecast_mykolaiv(5.0, 'липень')",
        output_data="Очікувана добова генерація: 25.83 кВт·год.",
        duration_ms=2,
    )
    logger.save("trajectory.json", query="Тестовий запит")