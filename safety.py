"""Захисні механізми для ReAct-агента:
- max_steps (обмеження кількості ітерацій),
- TimeoutGuard (загальний тайм-аут через time.monotonic),
- LoopDetector (детекція повторюваних tool calls).
"""

from dataclasses import dataclass
import hashlib
import json
import time


@dataclass
class SafetyConfig:
    """Налаштування лімітів безпеки для одного запуску агента."""

    max_steps: int = 10
    timeout_seconds: float = 120.0
    max_repeats: int = 3


class TimeoutGuard:
    """Контролер загального часу виконання агента через time.monotonic()."""

    def __init__(self, timeout_seconds: float = 120.0) -> None:
        self.timeout_seconds = timeout_seconds
        self._start_time = time.monotonic()

    def reset(self) -> None:
        """Скидає таймер перед новим запуском агента."""
        self._start_time = time.monotonic()

    def elapsed(self) -> float:
        """Повертає кількість секунд, що минули від старту."""
        return time.monotonic() - self._start_time

    def is_expired(self) -> bool:
        """Повертає True, якщо перевищено ліміт часу."""
        return self.elapsed() >= self.timeout_seconds


class LoopDetector:
    """Детекція зациклення агента — однакових tool calls поспіль."""

    def __init__(self, max_repeats: int = 3) -> None:
        self.max_repeats = max_repeats
        self.recent_calls: list[str] = []

    def reset(self) -> None:
        """Очищає історію викликів перед новим запуском."""
        self.recent_calls.clear()

    def _make_hash(self, tool_name: str, args: dict) -> str:
        """Створює стабільний MD5-хеш для назви tool та його аргументів."""
        # sort_keys=True гарантує однаковий хеш незалежно від порядку ключів у dict
        normalized_args = json.dumps(args, sort_keys=True, ensure_ascii=False)
        payload = f"{tool_name}:{normalized_args}".encode("utf-8")
        return hashlib.md5(payload).hexdigest()

    def check(self, tool_name: str, args: dict) -> bool:
        """Фіксує виклик і повертає True, якщо виявлено зациклення (N однакових поспіль)."""
        call_hash = self._make_hash(tool_name, args)
        self.recent_calls.append(call_hash)

        if len(self.recent_calls) >= self.max_repeats:
            last_n = self.recent_calls[-self.max_repeats :]
            if len(set(last_n)) == 1:
                return True
        return False


if __name__ == "__main__":
    print("=== Тест LoopDetector ===")
    detector = LoopDetector(max_repeats=3)
    for i in range(1, 4):
        is_loop = detector.check("get_solar_forecast_mykolaiv", {"panel_power_kw": 5.0, "month": "липень"})
        print(f"Виклик #{i}: зациклення = {is_loop}")

    print("\n=== Тест TimeoutGuard (ліміт 0.2 сек) ===")
    guard = TimeoutGuard(timeout_seconds=0.2)
    print(f"Одразу: expired={guard.is_expired()} ({guard.elapsed():.3f}с)")
    time.sleep(0.25)
    print(f"Після паузи: expired={guard.is_expired()} ({guard.elapsed():.3f}с)")