"""Unit-тести та демонстрація Pydantic-валідації для інструментів із tools.py."""

import unittest
from pydantic import ValidationError

from tools import (
    ALL_TOOLS,
    BatteryAutonomyInput,
    ElectricityCostInput,
    HouseholdLoadInput,
    SolarForecastInput,
    calculate_battery_autonomy,
    calculate_home_electricity_cost,
    calculate_household_load,
    get_solar_forecast_mykolaiv,
)


class TestSolarHouseholdTools(unittest.TestCase):
    """Перевірка коректної роботи та Pydantic-валідації всіх 4 інструментів."""

    # ── 1. calculate_household_load ──────────────────────────────────
    def test_household_load_valid(self) -> None:
        res = calculate_household_load.invoke(
            {"appliances": [" Холодильник ", "газовий котел", "роутер"], "inverter_kw": 3.0}
        )
        self.assertIn("285 Вт", res)
        self.assertIn("НОРМА", res)

    def test_household_load_overload(self) -> None:
        res = calculate_household_load.invoke(
            {"appliances": ["бойлер", "електрочайник"], "inverter_kw": 2.0}
        )
        self.assertIn("ПЕРЕВАНТАЖЕННЯ", res)

    def test_household_load_invalid_inputs(self) -> None:
        with self.assertRaises(ValidationError):
            HouseholdLoadInput(appliances=[], inverter_kw=3.0)
        with self.assertRaises(ValidationError):
            HouseholdLoadInput(appliances=["зварювальний апарат"], inverter_kw=3.0)
        with self.assertRaises(ValidationError):
            HouseholdLoadInput(appliances=["роутер"], inverter_kw=50.0)

    # ── 2. calculate_battery_autonomy ────────────────────────────────
    def test_battery_autonomy_valid(self) -> None:
        res = calculate_battery_autonomy.invoke(
            {"battery_kwh": 5.12, "load_watts": 300, "battery_type": "lifepo4", "soc_percent": 100}
        )
        self.assertIn("LiFePO4", res)
        self.assertIn("год", res)

    def test_battery_autonomy_invalid_inputs(self) -> None:
        with self.assertRaises(ValidationError):
            BatteryAutonomyInput(battery_kwh=-5.0, load_watts=300)
        with self.assertRaises(ValidationError):
            BatteryAutonomyInput(battery_kwh=5.0, load_watts=300, battery_type="Nickel")
        with self.assertRaises(ValidationError):
            BatteryAutonomyInput(battery_kwh=5.0, load_watts=300, soc_percent=120)

    # ── 3. get_solar_forecast_mykolaiv ───────────────────────────────
    def test_solar_forecast_valid(self) -> None:
        res = get_solar_forecast_mykolaiv.invoke(
            {"panel_power_kw": 5.0, "month": " Липень ", "weather": "ясно"}
        )
        self.assertIn("Миколаїв", res)
        self.assertIn("25.83 кВт·год", res)

    def test_solar_forecast_invalid_inputs(self) -> None:
        with self.assertRaises(ValidationError):
            SolarForecastInput(panel_power_kw=5.0, month="тринадцятий")
        with self.assertRaises(ValidationError):
            SolarForecastInput(panel_power_kw=5.0, month="липень", weather="ураган")
        with self.assertRaises(ValidationError):
            SolarForecastInput(panel_power_kw=25.0, month="липень")

    # ── 4. calculate_home_electricity_cost ───────────────────────────
    def test_electricity_cost_night_tariff(self) -> None:
        res = calculate_home_electricity_cost.invoke(
            {"daily_kwh": 5.0, "days": 30, "tariff_mode": "night"}
        )
        self.assertIn("324.00 грн", res)
        self.assertIn("Економія порівняно з денним тарифом", res)

    def test_electricity_cost_invalid_inputs(self) -> None:
        with self.assertRaises(ValidationError):
            ElectricityCostInput(daily_kwh=0, days=30)
        with self.assertRaises(ValidationError):
            ElectricityCostInput(daily_kwh=10, days=400)
        with self.assertRaises(ValidationError):
            ElectricityCostInput(daily_kwh=10, days=30, tariff_mode="industrial")

    def test_all_tools_registered(self) -> None:
        self.assertEqual(len(ALL_TOOLS), 4)


def demo_validation_errors() -> None:
    """Наочна демонстрація спрацювання Pydantic-валідації (очікувані помилки)."""
    print("=== Демонстрація очікуваних помилок валідації ===")
    invalid_cases = [
        ("HouseholdLoadInput", lambda: HouseholdLoadInput(appliances=["неіснуючий прилад"], inverter_kw=3.0)),
        ("BatteryAutonomyInput", lambda: BatteryAutonomyInput(battery_kwh=5.0, load_watts=300, soc_percent=150)),
        ("SolarForecastInput", lambda: SolarForecastInput(panel_power_kw=5.0, month="марс", weather="ясно")),
        ("ElectricityCostInput", lambda: ElectricityCostInput(daily_kwh=10.0, days=0, tariff_mode="day")),
    ]
    for name, call in invalid_cases:
        try:
            call()
        except ValidationError as e:
            first_msg = e.errors()[0]["msg"]
            print(f"[OK] {name} заблокував некоректні дані -> {first_msg}")
    print("=" * 50)


if __name__ == "__main__":
    demo_validation_errors()
    unittest.main(verbosity=2)