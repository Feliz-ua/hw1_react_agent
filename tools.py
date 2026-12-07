"""Інструменти (tools) для ReAct-агента з домену:
«Сонячна енергетика та резервне живлення вдома у м. Миколаїв».
"""

from typing import List
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

# ── Довідник типових побутових приладів (робоча потужність у Вт і пусковий коефіцієнт) ──
HOUSEHOLD_APPLIANCES: dict[str, dict[str, float]] = {
    "холодильник": {"watts": 150, "surge": 3.0},
    "газовий котел": {"watts": 120, "surge": 1.2},
    "роутер": {"watts": 15, "surge": 1.0},
    "ноутбук": {"watts": 65, "surge": 1.0},
    "освітлення": {"watts": 80, "surge": 1.0},
    "телевізор": {"watts": 100, "surge": 1.0},
    "насос": {"watts": 600, "surge": 2.5},
    "бойлер": {"watts": 1500, "surge": 1.0},
    "кондиціонер": {"watts": 1000, "surge": 2.0},
    "мікрохвильовка": {"watts": 1200, "surge": 1.2},
    "пральна машина": {"watts": 1800, "surge": 1.5},
    "електрочайник": {"watts": 2000, "surge": 1.0},
}

# ── Глибина безпечного розряду (DoD) для побутових АКБ ──
BATTERY_DOD: dict[str, tuple[str, float]] = {
    "lifepo4": ("LiFePO4", 0.90),
    "li-ion": ("Li-ion", 0.85),
    "agm": ("AGM", 0.50),
    "gel": ("GEL", 0.50),
}


# ══════════════════════════════════════════════════════════════════════
# ІНСТРУМЕНТ 1: Розрахунок навантаження приладів та перевірка інвертора
# ══════════════════════════════════════════════════════════════════════
class HouseholdLoadInput(BaseModel):
    """Параметри для розрахунку побутового навантаження та перевірки інвертора."""

    model_config = ConfigDict(str_strip_whitespace=True)

    appliances: List[str] = Field(
        description=(
            "Список назв побутових приладів українською, які працюватимуть одночасно. "
            "Доступні варіанти: холодильник, газовий котел, роутер, ноутбук, освітлення, "
            "телевізор, насос, бойлер, кондиціонер, мікрохвильовка, пральна машина, електрочайник."
        )
    )
    inverter_kw: float = Field(
        description="Номінальна потужність домашнього інвертора або зарядної станції в кВт (від 0.5 до 15.0)."
    )

    @field_validator("appliances")
    @classmethod
    def validate_appliances(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("Список приладів не може бути порожнім.")
        normalized = [item.strip().lower() for item in v if item.strip()]
        if not normalized:
            raise ValueError("Список приладів містить лише порожні рядки.")
        unknown = [item for item in normalized if item not in HOUSEHOLD_APPLIANCES]
        if unknown:
            allowed = ", ".join(HOUSEHOLD_APPLIANCES.keys())
            raise ValueError(
                f"Невідомі прилади: {', '.join(unknown)}. Доступні прилади: {allowed}."
            )
        return normalized

    @field_validator("inverter_kw")
    @classmethod
    def validate_inverter_kw(cls, v: float) -> float:
        if not 0.5 <= v <= 15.0:
            raise ValueError(
                "Потужність побутового інвертора має бути в межах від 0.5 до 15.0 кВт."
            )
        return v


@tool(args_schema=HouseholdLoadInput)
def calculate_household_load(appliances: List[str], inverter_kw: float) -> str:
    """Розрахувати сумарне навантаження побутових приладів і перевірити, чи витримає інвертор.

    Використовуйте цей інструмент, коли користувач запитує, чи можна одночасно
    підключити певні домашні прилади до інвертора чи зарядної станції під час блекауту,
    або коли потрібно дізнатися сумарну потужність у ватах для подальшого розрахунку автономності.

    Приклад: calculate_household_load(appliances=["холодильник", "газовий котел", "роутер"], inverter_kw=3.0)
    """
    inverter_watts = inverter_kw * 1000
    running_watts = 0.0
    max_surge_extra = 0.0
    details = []

    for name in appliances:
        info = HOUSEHOLD_APPLIANCES[name]
        w = info["watts"]
        surge_extra = w * (info["surge"] - 1.0)
        running_watts += w
        if surge_extra > max_surge_extra:
            max_surge_extra = surge_extra
        details.append(f"{name} ({int(w)} Вт)")

    # Пікове навантаження: робоча потужність усіх приладів + найбільший пусковий сплеск
    peak_watts = running_watts + max_surge_extra
    load_percent = (running_watts / inverter_watts) * 100

    # Оцінка запасу потужності (короткочасний пік допускається до 1.5x від номіналу)
    if running_watts > inverter_watts or peak_watts > inverter_watts * 1.5:
        verdict = "ПЕРЕВАНТАЖЕННЯ: інвертор не витримає, потрібно відключити частину приладів."
    elif load_percent > 80:
        verdict = "МЕЖА МОЖЛИВОСТЕЙ: навантаження понад 80% номіналу, бажано зменшити споживання."
    else:
        verdict = "НОРМА: інвертор безпечно витримає обрані прилади."

    return (
        f"Прилади: {', '.join(details)}.\n"
        f"Сумарне робоче навантаження: {int(running_watts)} Вт.\n"
        f"Пікове пускове навантаження: {int(peak_watts)} Вт.\n"
        f"Завантаження інвертора ({inverter_kw} кВт): {load_percent:.1f}%.\n"
        f"Висновок: {verdict}"
    )


# ══════════════════════════════════════════════════════════════════════
# ІНСТРУМЕНТ 2: Розрахунок автономності від домашнього АКБ / станції
# ══════════════════════════════════════════════════════════════════════
class BatteryAutonomyInput(BaseModel):
    """Параметри для розрахунку часу автономної роботи від акумулятора."""

    model_config = ConfigDict(str_strip_whitespace=True)

    battery_kwh: float = Field(
        description="Номінальна ємність домашнього акумулятора або зарядної станції в кВт·год (від 0.5 до 30.0)."
    )
    load_watts: float = Field(
        description="Сумарне середнє навантаження будинку або квартири у ватах (від 20 до 10000)."
    )
    battery_type: str = Field(
        default="LiFePO4",
        description="Тип акумулятора: 'LiFePO4', 'Li-ion', 'AGM' або 'GEL'. За замовчуванням 'LiFePO4'.",
    )
    soc_percent: float = Field(
        default=100.0,
        description="Поточний рівень заряду акумулятора у відсотках (від 10 до 100).",
    )

    @field_validator("battery_kwh")
    @classmethod
    def validate_battery_kwh(cls, v: float) -> float:
        if not 0.5 <= v <= 30.0:
            raise ValueError("Ємність побутового АКБ має бути від 0.5 до 30.0 кВт·год.")
        return v

    @field_validator("load_watts")
    @classmethod
    def validate_load_watts(cls, v: float) -> float:
        if not 20 <= v <= 10000:
            raise ValueError("Навантаження має бути в межах від 20 до 10000 Вт.")
        return v

    @field_validator("battery_type")
    @classmethod
    def validate_battery_type(cls, v: str) -> str:
        key = v.strip().lower()
        if key not in BATTERY_DOD:
            raise ValueError("Підтримувані типи АКБ: LiFePO4, Li-ion, AGM, GEL.")
        return BATTERY_DOD[key][0]

    @field_validator("soc_percent")
    @classmethod
    def validate_soc(cls, v: float) -> float:
        if not 10.0 <= v <= 100.0:
            raise ValueError("Рівень заряду (SoC) має бути від 10% до 100%.")
        return v


@tool(args_schema=BatteryAutonomyInput)
def calculate_battery_autonomy(
    battery_kwh: float,
    load_watts: float,
    battery_type: str = "LiFePO4",
    soc_percent: float = 100.0,
) -> str:
    """Розрахувати час автономної роботи домогосподарства від акумулятора під час відключення світла.

    Використовуйте цей інструмент, коли потрібно дізнатися, на скільки годин вистачить
    заряду домашнього АКБ або зарядної станції при заданому навантаженні у ватах.

    Приклад: calculate_battery_autonomy(battery_kwh=5.12, load_watts=350, battery_type="LiFePO4", soc_percent=80)
    """
    canonical_name, dod = BATTERY_DOD[battery_type.lower()]
    inverter_efficiency = 0.90  # Середній ККД побутового інвертора (~90%)

    usable_kwh = battery_kwh * (soc_percent / 100.0) * dod * inverter_efficiency
    hours_total = (usable_kwh * 1000.0) / load_watts
    whole_hours = int(hours_total)
    minutes = int(round((hours_total - whole_hours) * 60))
    if minutes == 60:
        whole_hours += 1
        minutes = 0

    if hours_total >= 8:
        status = "Високий запас — вистачить на тривале відключення (8+ год)."
    elif hours_total >= 4:
        status = "Достатньо для стандартного графіка відключень (4–6 год)."
    else:
        status = "Низький запас (менше 4 год) — варто вимкнути другорядні прилади."

    return (
        f"АКБ: {battery_kwh} кВт·год ({canonical_name}, DoD {int(dod * 100)}%, заряд {soc_percent:.0f}%).\n"
        f"Корисна доступна енергія (з урахуванням ККД інвертора 90%): {usable_kwh:.2f} кВт·год.\n"
        f"Навантаження: {load_watts:.0f} Вт.\n"
        f"Орієнтовний час автономної роботи: {whole_hours} год {minutes} хв ({hours_total:.2f} год).\n"
        f"Оцінка: {status}"
    )
    
 # ── Середні пікові сонячні години (PSH) для м. Миколаїв (~46.97° пн. ш.) ──
MYKOLAIV_PSH: dict[str, float] = {
    "січень": 1.7,
    "лютий": 2.4,
    "березень": 3.6,
    "квітень": 4.8,
    "травень": 5.7,
    "червень": 6.1,
    "липень": 6.3,
    "серпень": 5.8,
    "вересень": 4.5,
    "жовтень": 3.2,
    "листопад": 1.9,
    "грудень": 1.4,
}

WEATHER_FACTORS: dict[str, float] = {
    "ясно": 1.0,
    "мінлива хмарність": 0.65,
    "похмуро": 0.25,
}

# ── Побутові тарифи на електроенергію в Україні (грн/кВт·год) ──
TARIFF_MODES: dict[str, tuple[str, float]] = {
    "day": ("Денний / стандартний тариф", 4.32),
    "night": ("Нічний тариф (двозонний лічильник, 23:00–07:00)", 2.16),
    "solar_savings": ("Економія від власної СЕС (заміщення денного тарифу)", 4.32),
}


# ══════════════════════════════════════════════════════════════════════
# ІНСТРУМЕНТ 3: Прогноз добової сонячної генерації у м. Миколаїв
# ══════════════════════════════════════════════════════════════════════
class SolarForecastInput(BaseModel):
    """Параметри для оцінки добової сонячної генерації у м. Миколаїв."""

    model_config = ConfigDict(str_strip_whitespace=True)

    panel_power_kw: float = Field(
        description="Встановлена потужність домашніх сонячних панелей у кВт (від 0.3 до 15.0)."
    )
    month: str = Field(
        description="Назва місяця українською у називному відмінку (наприклад, 'липень', 'грудень')."
    )
    weather: str = Field(
        default="ясно",
        description="Погодні умови: 'ясно', 'мінлива хмарність' або 'похмуро'. За замовчуванням 'ясно'.",
    )

    @field_validator("panel_power_kw")
    @classmethod
    def validate_panel_power(cls, v: float) -> float:
        if not 0.3 <= v <= 15.0:
            raise ValueError(
                "Потужність домашніх сонячних панелей має бути від 0.3 до 15.0 кВт."
            )
        return v

    @field_validator("month")
    @classmethod
    def validate_month(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in MYKOLAIV_PSH:
            allowed = ", ".join(MYKOLAIV_PSH.keys())
            raise ValueError(f"Некоректний місяць '{v}'. Доступні варіанти: {allowed}.")
        return normalized

    @field_validator("weather")
    @classmethod
    def validate_weather(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in WEATHER_FACTORS:
            allowed = ", ".join(WEATHER_FACTORS.keys())
            raise ValueError(f"Некоректна погода '{v}'. Доступні варіанти: {allowed}.")
        return normalized


@tool(args_schema=SolarForecastInput)
def get_solar_forecast_mykolaiv(
    panel_power_kw: float,
    month: str,
    weather: str = "ясно",
) -> str:
    """Оцінити добову генерацію домашньої сонячної електростанції у м. Миколаїв.

    Використовуйте цей інструмент, коли користувач запитує, скільки електроенергії
    згенерують сонячні панелі в Миколаєві у певному місяці та за певної погоди.

    Args:
        panel_power_kw: Потужність сонячних панелей у кВт (0.3–15.0).
        month: Місяць українською (наприклад, 'липень').
        weather: Погодні умови ('ясно', 'мінлива хмарність', 'похмуро').

    Returns:
        Рядок із прогнозом добової генерації в кВт·год та практичним поясненням.
    """
    psh = MYKOLAIV_PSH[month]
    weather_factor = WEATHER_FACTORS[weather]
    system_efficiency = 0.82  # Враховує втрати в інверторі, кабелях і нагрів панелей

    daily_kwh = panel_power_kw * psh * weather_factor * system_efficiency

    if daily_kwh >= 10:
        note = "Вистачить для повного добового покриття середнього домогосподарства та зарядки АКБ."
    elif daily_kwh >= 4:
        note = "Достатньо для підзарядки домашнього АКБ та базових приладів."
    else:
        note = "Невелика генерація — бажано доповнити зарядкою АКБ від мережі за нічним тарифом."

    return (
        f"Прогноз генерації СЕС у м. Миколаїв ({month}, {weather}):\n"
        f"Потужність панелей: {panel_power_kw} кВт (PSH: {psh} год, коеф. погоди: {weather_factor}).\n"
        f"Очікувана добова генерація: {daily_kwh:.2f} кВт·год.\n"
        f"Оцінка: {note}"
    )


# ══════════════════════════════════════════════════════════════════════
# ІНСТРУМЕНТ 4: Розрахунок вартості зарядки або економії за тарифами
# ══════════════════════════════════════════════════════════════════════
class ElectricityCostInput(BaseModel):
    """Параметри для розрахунку вартості електроенергії або економії від СЕС."""

    model_config = ConfigDict(str_strip_whitespace=True)

    daily_kwh: float = Field(
        description="Добовий обсяг електроенергії в кВт·год (генерація СЕС або зарядка АКБ, від 0.5 до 100.0)."
    )
    days: int = Field(
        default=30,
        description="Період розрахунку в днях (від 1 до 365). За замовчуванням 30.",
    )
    tariff_mode: str = Field(
        default="solar_savings",
        description=(
            "Режим розрахунку: 'day' (денний тариф 4.32 грн), "
            "'night' (нічний двозонний тариф 2.16 грн) або "
            "'solar_savings' (економія від власної СЕС за тарифом 4.32 грн)."
        ),
    )

    @field_validator("daily_kwh")
    @classmethod
    def validate_daily_kwh(cls, v: float) -> float:
        if not 0.5 <= v <= 100.0:
            raise ValueError(
                "Добовий обсяг електроенергії для домогосподарства має бути від 0.5 до 100.0 кВт·год."
            )
        return v

    @field_validator("days")
    @classmethod
    def validate_days(cls, v: int) -> int:
        if not 1 <= v <= 365:
            raise ValueError("Період розрахунку має бути від 1 до 365 днів.")
        return v

    @field_validator("tariff_mode")
    @classmethod
    def validate_tariff_mode(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in TARIFF_MODES:
            allowed = ", ".join(TARIFF_MODES.keys())
            raise ValueError(f"Невідомий режим тарифу '{v}'. Доступні варіанти: {allowed}.")
        return normalized


@tool(args_schema=ElectricityCostInput)
def calculate_home_electricity_cost(
    daily_kwh: float,
    days: int = 30,
    tariff_mode: str = "solar_savings",
) -> str:
    """Розрахувати вартість зарядки АКБ або фінансову економію від СЕС для домогосподарства.

    Використовуйте цей інструмент, коли користувач запитує про витрати на зарядку
    акумулятора за денним чи нічним тарифом або про економію в гривнях від сонячних панелей.

    Args:
        daily_kwh: Обсяг електроенергії за добу в кВт·год (0.5–100.0).
        days: Кількість днів розрахунку (1–365).
        tariff_mode: 'day', 'night' або 'solar_savings'.

    Returns:
        Рядок із сумарним обсягом енергії та сумою в гривнях.
    """
    label, rate = TARIFF_MODES[tariff_mode]
    total_kwh = daily_kwh * days
    total_uah = total_kwh * rate

    extra = ""
    if tariff_mode == "night":
        day_cost = total_kwh * TARIFF_MODES["day"][1]
        saved_uah = day_cost - total_uah
        extra = f"\nЕкономія порівняно з денним тарифом: {saved_uah:.2f} грн."

    return (
        f"Режим: {label} ({rate:.2f} грн/кВт·год).\n"
        f"Період: {days} дн. × {daily_kwh:.2f} кВт·год/добу = {total_kwh:.2f} кВт·год.\n"
        f"Сума: {total_uah:.2f} грн.{extra}"
    )


# ── Зведений список усіх інструментів для підключення до LangGraph ──
ALL_TOOLS = [
    calculate_household_load,
    calculate_battery_autonomy,
    get_solar_forecast_mykolaiv,
    calculate_home_electricity_cost,
]   