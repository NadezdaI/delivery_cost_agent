from langgraph.graph import StateGraph, START, END
from src.agent.state import AgentState
from src.agent.nodes import validator_node, calculator_node, ask_missing_node
from langgraph.checkpoint.memory import MemorySaver

# Функция-роутер для Conditional Edge
def route_after_validation(state: AgentState):
    # Если на этапе валидации выявлен перевес/габариты
    if state.get("rejection_reason"):
        # Возвращаем текстовое сообщение с отказом и завершаем граф
        return "reject"
        
    # Проверяем заполненность обязательных слотов
    required_fields = ["origin", "destination", "weight", "size", "ship_date"]
    for field in required_fields:
        if state.get(field) is None:
            return "ask_more" # Данных мало -> идем на уточнение
            
    return "calculate" # Все супер -> идем считать

# Собираем граф
workflow = StateGraph(AgentState)

# Добавляем ноды
workflow.add_node("validator", validator_node)
workflow.add_node("ask_missing", ask_missing_node)
workflow.add_node("calculator", calculator_node)

# Логика переходов
workflow.add_edge(START, "validator")

# Бинарное/тройное ветвление из валидатора
workflow.add_conditional_edges(
    "validator",
    route_after_validation,
    {
        "ask_more": "ask_missing",
        "calculate": "calculator",
        "reject": END # если отказ по весу, LangGraph просто вернет текущий state с причиной
    }
)

workflow.add_edge("ask_missing", END)
workflow.add_edge("calculator", END)

memory = MemorySaver()

# Компилируем граф
graph = workflow.compile(checkpointer=memory)