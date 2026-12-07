"""LangGraph ReAct-агент із захисними механізмами та JSON-логуванням.
Домен: «Сонячна енергетика та резервне живлення вдома у м. Миколаїв».
"""

import operator
import os
import time
from typing import Any, Annotated, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from logger import TrajectoryLogger
from safety import LoopDetector, SafetyConfig, TimeoutGuard
from tools import ALL_TOOLS

load_dotenv()

SYSTEM_PROMPT = (
    "Ти — практичний інженер-консультант із домашньої сонячної енергетики "
    "та резервного живлення для побутових споживачів у м. Миколаїв. "
    "Завжди використовуй доступні інструменти для точних розрахунків, а не рахуй в умі. "
    "Якщо результат одного інструменту потрібен як вхід для іншого — викликай їх послідовно. "
    "Відповідай зрозумілою українською мовою."
)


# ── 1. Pydantic-модель структурованої відповіді ──────────────────
class AgentResponse(BaseModel):
    """Структурована фінальна відповідь ReAct-агента."""

    answer: str = Field(
        description="Чітка, практична фінальна відповідь користувачу українською мовою."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Рівень впевненості у відповіді від 0.0 до 1.0.",
    )
    sources: List[str] = Field(
        default_factory=list,
        description="Список назв інструментів або джерел даних, на основі яких сформовано відповідь.",
    )


# ── 2. Стан графа (State) ────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int
    stop_reason: str
    structured_response: Optional[AgentResponse]


# ── 3. Ініціалізація LLM ─────────────────────────────────────────
def create_llm() -> ChatOpenRouter:
    """Створює клієнт ChatOpenRouter із параметрами з .env."""
    model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    return ChatOpenRouter(model=model_name, temperature=0.1)


base_llm = create_llm()
default_llm_with_tools = base_llm.bind_tools(ALL_TOOLS)
structured_llm = base_llm.with_structured_output(AgentResponse)


# ── 4. Побудова графа із захистом і логером ──────────────────────
def build_graph(
    safety_config: Optional[SafetyConfig] = None,
    logger: Optional[TrajectoryLogger] = None,
    custom_llm_with_tools: Any = None,
):
    """Будує StateGraph: START → agent ↔ tools → formatter → END із захисними механізмами."""
    config = safety_config or SafetyConfig()
    traj_logger = logger or TrajectoryLogger()
    active_llm = custom_llm_with_tools or default_llm_with_tools

    timeout_guard = TimeoutGuard(timeout_seconds=config.timeout_seconds)
    loop_detector = LoopDetector(max_repeats=config.max_repeats)
    raw_tool_node = ToolNode(ALL_TOOLS)
    log_counter = {"n": 0}

    def next_log_step() -> int:
        log_counter["n"] += 1
        return log_counter["n"]

    # ── Вузол agent із перевірками timeout, max_steps і LoopDetector ──
    def agent_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        step = state.get("step_count", 0)
        last_input = state["messages"][-1].content if state["messages"] else ""

        # Захист 1: перевірка загального тайм-ауту
        if timeout_guard.is_expired():
            msg = (
                f"Перевищено тайм-аут виконання ({config.timeout_seconds} с). "
                f"Часткова відповідь: виконано {step} кроків."
            )
            print(f"[SAFETY: timeout] {msg}")
            traj_logger.log_step(
                step_number=next_log_step(),
                node_name="agent",
                input_data=last_input,
                output_data=msg,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return {
                "messages": [AIMessage(content=msg)],
                "step_count": step,
                "stop_reason": "timeout",
            }

        # Захист 2: перевірка ліміту кроків (max_steps)
        if step >= config.max_steps:
            msg = (
                f"Досягнуто ліміт кроків ({config.max_steps}). "
                f"Часткова відповідь: оброблено {step} кроків."
            )
            print(f"[SAFETY: max_steps] {msg}")
            traj_logger.log_step(
                step_number=next_log_step(),
                node_name="agent",
                input_data=last_input,
                output_data=msg,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return {
                "messages": [AIMessage(content=msg)],
                "step_count": step,
                "stop_reason": "max_steps",
            }

        # Основний виклик LLM
        print(f"\n[NODE: agent] Крок #{step + 1}/{config.max_steps} | Повідомлень: {len(state['messages'])}")
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = active_llm.invoke(messages)
        duration_ms = int((time.monotonic() - t0) * 1000)

        # Захист 3: перевірка зациклення (повторювані однакові tool_calls)
        if getattr(response, "tool_calls", None):
            for tc in response.tool_calls:
                if loop_detector.check(tc["name"], tc.get("args", {})):
                    msg = (
                        f"Виявлено зациклення: інструмент '{tc['name']}' викликано "
                        f"{config.max_repeats} разів поспіль з однаковими аргументами. Виконання зупинено."
                    )
                    print(f"[SAFETY: loop_detected] {msg}")
                    traj_logger.log_step(
                        step_number=next_log_step(),
                        node_name="agent",
                        input_data=last_input,
                        output_data=msg,
                        tool_calls=response.tool_calls,
                        duration_ms=duration_ms,
                    )
                    return {
                        "messages": [AIMessage(content=msg)],
                        "step_count": step + 1,
                        "stop_reason": "loop_detected",
                    }

            names = [tc["name"] for tc in response.tool_calls]
            print(f"[NODE: agent] Виклик інструментів: {names}")
            traj_logger.log_step(
                step_number=next_log_step(),
                node_name="agent",
                input_data=last_input,
                output_data=f"Tool calls: {names}",
                tool_calls=response.tool_calls,
                duration_ms=duration_ms,
            )
        else:
            print("[NODE: agent] Інструменти не потрібні -> переходимо у formatter.")
            traj_logger.log_step(
                step_number=next_log_step(),
                node_name="agent",
                input_data=last_input,
                output_data=response.content,
                duration_ms=duration_ms,
            )

        return {
            "messages": [response],
            "step_count": step + 1,
            "stop_reason": "completed",
        }

    # ── Вузол tools (обгортка над ToolNode для логування) ────────
    def tools_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        last_msg = state["messages"][-1]
        requested_calls = getattr(last_msg, "tool_calls", [])

        result = raw_tool_node.invoke(state)
        duration_ms = int((time.monotonic() - t0) * 1000)

        tool_outputs = [m.content for m in result.get("messages", [])]
        traj_logger.log_step(
            step_number=next_log_step(),
            node_name="tools",
            input_data=requested_calls,
            output_data=" | ".join(tool_outputs),
            tool_calls=requested_calls,
            duration_ms=duration_ms,
        )
        return result

    # ── Вузол formatter (структурований вивід Pydantic) ──────────
    def formatter_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        print("[NODE: formatter] Формую структуровану відповідь (AgentResponse)...")
        raw_answer = state["messages"][-1].content
        stop_reason = state.get("stop_reason", "completed")

        used_tools: List[str] = []
        for msg in state["messages"]:
            if isinstance(msg, ToolMessage) and msg.name and msg.name not in used_tools:
                used_tools.append(msg.name)

        # Якщо спрацював захисний механізм, не витрачаємо зайвий виклик LLM у formatter
        if stop_reason != "completed":
            structured = AgentResponse(
                answer=raw_answer,
                confidence=0.2,
                sources=used_tools,
            )
        else:
            prompt = (
                "Перетвори наведену нижче відповідь консультанта на структурований об'єкт AgentResponse.\n"
                f"Фактично викликані інструменти: {used_tools if used_tools else ['без виклику інструментів']}.\n"
                "Оціни confidence від 0.0 до 1.0.\n\n"
                f"Текст відповіді:\n{raw_answer}"
            )
            structured = structured_llm.invoke([HumanMessage(content=prompt)])
            if used_tools and not structured.sources:
                structured.sources = used_tools

        traj_logger.log_step(
            step_number=next_log_step(),
            node_name="formatter",
            input_data=raw_answer,
            output_data=structured.model_dump_json(),
            duration_ms=int((time.monotonic() - t0) * 1000),
        )
        return {"structured_response": structured}

    # ── Router ───────────────────────────────────────────────────
    def should_continue(state: AgentState) -> Literal["tools", "formatter"]:
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None):
            return "tools"
        return "formatter"

    # ── Збірка графа ─────────────────────────────────────────────
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("formatter", formatter_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("tools", "agent")
    graph.add_edge("formatter", END)

    return graph.compile()


def run_agent(
    query: str,
    safety_config: Optional[SafetyConfig] = None,
    trajectory_path: Optional[str] = None,
    custom_llm_with_tools: Any = None,
) -> dict:
    """Запускає агента із захисними механізмами та (опційно) зберігає траєкторію у JSON."""
    logger = TrajectoryLogger()
    app = build_graph(
        safety_config=safety_config,
        logger=logger,
        custom_llm_with_tools=custom_llm_with_tools,
    )
    result = app.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "step_count": 0,
            "stop_reason": "completed",
            "structured_response": None,
        }
    )
    if trajectory_path:
        logger.save(
            filepath=trajectory_path,
            query=query,
            stop_reason=result.get("stop_reason", "completed"),
        )
    return result


# ── Демонстрація нормальної роботи та всіх 3 захисних механізмів ─
if __name__ == "__main__":
    print("=" * 65)
    print("ДЕМО 1: Звичайний запуск + збереження траєкторії у trajectory.json")
    print("=" * 65)
    res_ok = run_agent(
        query=(
            "У мене в Миколаєві сонячні панелі 5 кВт. Скільки вони згенерують "
            "за день у липні за ясної погоди та скільки гривень це зекономить за 30 днів?"
        ),
        safety_config=SafetyConfig(max_steps=10, timeout_seconds=120, max_repeats=3),
        trajectory_path="trajectory.json",
    )
    print(f"stop_reason: {res_ok['stop_reason']} | кроків: {res_ok['step_count']}")
    print(res_ok["structured_response"].model_dump_json(indent=2))

    print("\n" + "=" * 65)
    print("ДЕМО 2: Спрацювання max_steps (штучний ліміт max_steps=1)")
    print("=" * 65)
    res_steps = run_agent(
        query="Порахуй генерацію 5 кВт панелей у липні в Миколаєві та економію за 30 днів.",
        safety_config=SafetyConfig(max_steps=1, timeout_seconds=120, max_repeats=3),
    )
    print(f"stop_reason: {res_steps['stop_reason']} | відповідь: {res_steps['structured_response'].answer}")

    print("\n" + "=" * 65)
    print("ДЕМО 3: Спрацювання timeout (штучний ліміт timeout_seconds=0.0)")
    print("=" * 65)
    res_timeout = run_agent(
        query="Перевір інвертор 3 кВт для холодильника і роутера.",
        safety_config=SafetyConfig(max_steps=10, timeout_seconds=0.0, max_repeats=3),
    )
    print(f"stop_reason: {res_timeout['stop_reason']} | відповідь: {res_timeout['structured_response'].answer}")

    print("\n" + "=" * 65)
    print("ДЕМО 4: Спрацювання LoopDetector (імітація зацикленої LLM)")
    print("=" * 65)

    class LoopingMockLLM:
        """Тестова заглушка LLM, яка щоразу викликає один і той самий tool."""

        def invoke(self, _messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_loop",
                        "name": "get_solar_forecast_mykolaiv",
                        "args": {"panel_power_kw": 5.0, "month": "липень", "weather": "ясно"},
                    }
                ],
            )

    res_loop = run_agent(
        query="Тест зациклення",
        safety_config=SafetyConfig(max_steps=10, timeout_seconds=120, max_repeats=3),
        custom_llm_with_tools=LoopingMockLLM(),
    )
    print(f"stop_reason: {res_loop['stop_reason']} | відповідь: {res_loop['structured_response'].answer}")