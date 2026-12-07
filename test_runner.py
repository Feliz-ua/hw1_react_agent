"""Запуск набору тест-кейсів для ReAct-агента та збереження результатів у test_results.json."""

import json
import time
from typing import Any

from agent import run_agent
from safety import SafetyConfig

# ── 5 тест-кейсів різної складності ──────────────────────────────
TEST_CASES: list[dict[str, str]] = [
    {
        "id": "TC-001",
        "complexity": "simple",
        "query": (
            "Скільки кВт·год за день згенерують домашні сонячні панелі "
            "потужністю 4 кВт у Миколаєві в травні за ясної погоди?"
        ),
        "expected": (
            "Очікувана добова генерація (~18.70 кВт·год) для 4 кВт у травні "
            "через виклик get_solar_forecast_mykolaiv."
        ),
    },
    {
        "id": "TC-002",
        "complexity": "simple",
        "query": (
            "Чи витримає домашній інвертор 3 кВт одночасну роботу бойлера, "
            "мікрохвильовки та холодильника?"
        ),
        "expected": (
            "Розрахунок сумарного робочого (2850 Вт) та пускового навантаження, "
            "попередження про межу можливостей/перевантаження через calculate_household_load."
        ),
    },
    {
        "id": "TC-003",
        "complexity": "medium",
        "query": (
            "У приватному будинку в Миколаєві стоять панелі 6 кВт. Скільки вони "
            "згенерують за день у липні за ясної погоди та скільки гривень це зекономить за 30 днів?"
        ),
        "expected": (
            "Послідовний ланцюжок: get_solar_forecast_mykolaiv (~31.00 кВт·год/добу) "
            "-> calculate_home_electricity_cost (~4017.60 грн за 30 днів)."
        ),
    },
    {
        "id": "TC-004",
        "complexity": "medium",
        "query": (
            "Порівняй, скільки годин протримається акумулятор LiFePO4 на 5 кВт·год "
            "проти AGM на 5 кВт·год при навантаженні 400 Вт і заряді 100%."
        ),
        "expected": (
            "Два виклики calculate_battery_autonomy і порівняння: "
            "LiFePO4 (~10.1 год, DoD 90%) проти AGM (~5.6 год, DoD 50%)."
        ),
    },
    {
        "id": "TC-005",
        "complexity": "complex",
        "query": (
            "Планую резервне живлення для будинку в Миколаєві на зиму (грудень, похмуро): "
            "інвертор 5 кВт, панелі 5 кВт, LiFePO4 АКБ на 10 кВт·год (заряд 80%). "
            "Перевір, чи витримає інвертор холодильник, газовий котел, насос і роутер, "
            "на скільки годин вистачить батареї при цьому навантаженні, скільки згенерують "
            "панелі за день і скільки коштуватиме дозаряджати по 5 кВт·год щоночі "
            "протягом 30 днів за нічним тарифом."
        ),
        "expected": (
            "Комплексний план через усі 4 інструменти: навантаження ~885 Вт (норма для 5 кВт), "
            "автономність АКБ ~7.3 год, зимова генерація ~1.44 кВт·год/добу, "
            "нічна зарядка 324.00 грн/міс."
        ),
    },
]


def extract_tool_calls(messages: list[Any]) -> list[str]:
    """Витягує список усіх назв викликаних інструментів із історії повідомлень."""
    called: list[str] = []
    for msg in messages:
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                called.append(tc.get("name", "unknown"))
    return called


def run_all_tests(output_path: str = "test_results.json") -> list[dict[str, Any]]:
    """Проганяє всі тест-кейси та зберігає зведені результати у JSON."""
    results: list[dict[str, Any]] = []
    safety_cfg = SafetyConfig(max_steps=10, timeout_seconds=120.0, max_repeats=3)

    for tc in TEST_CASES:
        print("\n" + "=" * 65)
        print(f"Запуск {tc['id']} [{tc['complexity']}]: {tc['query'][:70]}...")
        print("=" * 65)
        start = time.monotonic()

        try:
            res = run_agent(query=tc["query"], safety_config=safety_cfg)
            structured = res.get("structured_response")
            actual = structured.answer if structured else res["messages"][-1].content
            confidence = structured.confidence if structured else 0.0
            sources = structured.sources if structured else []
            steps = res.get("step_count", 0)
            stop_reason = res.get("stop_reason", "completed")
            tool_calls = extract_tool_calls(res.get("messages", []))
            status = "success" if stop_reason == "completed" else f"stopped:{stop_reason}"
        except Exception as e:
            actual = f"Error: {e}"
            confidence = 0.0
            sources = []
            steps = -1
            stop_reason = "error"
            tool_calls = []
            status = "error"

        elapsed_ms = int((time.monotonic() - start) * 1000)

        results.append(
            {
                "test_id": tc["id"],
                "complexity": tc["complexity"],
                "query": tc["query"],
                "expected": tc["expected"],
                "actual": actual[:500] + ("..." if len(actual) > 500 else ""),
                "confidence": confidence,
                "sources": sources,
                "status": status,
                "steps": steps,
                "tool_calls": tool_calls,
                "elapsed_ms": elapsed_ms,
                "stop_reason": stop_reason,
                "hit_max_steps": stop_reason == "max_steps",
                "hit_timeout": stop_reason == "timeout",
            }
        )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "#" * 65)
    print(f"Результати збережено у '{output_path}' ({len(results)} тест-кейсів):")
    for r in results:
        print(
            f"  {r['test_id']} [{r['complexity']:7s}] | {r['status']} | "
            f"кроків: {r['steps']} | tools: {len(r['tool_calls'])} | {r['elapsed_ms']} мс"
        )
    print("#" * 65)
    return results


if __name__ == "__main__":
    run_all_tests()