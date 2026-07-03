import streamlit as st
import uuid
from langchain_core.messages import HumanMessage, AIMessage
from src.agent.graph import graph

# Настройка страницы
st.set_page_config(page_title="Калькулятор Доставки AI", layout="wide", page_icon="📦")

st.title("Интеллектуальный калькулятор доставки")
st.caption(f"AI-агент на базе LangGraph & ChatGroq для автоматического расчета логистики.\n\nОграничения для демо-кейса: максимальный вес 10 кг, максимальные габариты 120 см по сумме измерений, только города РФ")

# Инициализируем сессию (thread_id) для LangGraph памяти, если её еще нет
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# Инициализируем историю сообщений для отображения в UI Streamlit
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "text": "Привет! Я помогу рассчитать стоимость и сроки доставки. Напишите, откуда и куда нужно отправить посылку, её вес, габариты и дату отправки."}
    ]

# Конфигурация для запуска графа
config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Разделяем интерфейс на две колонки: Чат и Панель мониторинга State
chat_col, state_col = st.columns([2, 1])

# --- ЛЕВАЯ КОЛОНКА: ЧАТ ---
with chat_col:
    st.subheader("Диалог с ассистентом")
    
    # Отображаем прошлые сообщения из истории
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["text"])

    # Поле ввода от пользователя
    if user_input := st.chat_input("Например: Мне нужно отправить коробку 20х20х10 см весом 2 кг из Москвы в Сочи завтра"):
        # Отображаем сообщение пользователя в UI
        with st.chat_message("user"):
            st.write(user_input)
        st.session_state.messages.append({"role": "user", "text": user_input})

        # Передаем сообщение в LangGraph
        inputs = {"messages": [HumanMessage(content=user_input)]}
        
        # Запускаем граф и забираем финальное состояние после выполнения
        with st.spinner("Агент анализирует данные..."):
            final_state = graph.invoke(inputs, config=config)
            
            # Достаем последнее сообщение, сгенерированное графом (из ask_missing или calculator)
            if final_state["messages"]:
                last_msg = final_state["messages"][-1]
                if isinstance(last_msg, AIMessage):
                    bot_response = last_msg.content
                    
                    # Отображаем ответ бота в UI
                    with st.chat_message("assistant"):
                        st.write(bot_response)
                    st.session_state.messages.append({"role": "assistant", "text": bot_response})
        
        # Перезапускаем интерфейс, чтобы обновить состояние в сайдбаре
        st.rerun()

# --- ПРАВАЯ КОЛОНКА: МОНИТОРИНГ STATE (СЛОТЫ) ---
with state_col:
    st.subheader("Текущий State Агента")
    st.info("Параметры, извлеченные LLM, в реальном времени.")

    # Чтобы вытащить текущие значения из памяти LangGraph для отображения в UI:
    current_graph_state = graph.get_state(config).values
    
    # Вспомогательная функция для красивого рендеринга статуса слотов
    def render_slot(label, value, unit=""):
        if value:
            st.success(f"**{label}:** {value} {unit}")
        else:
            st.warning(f"**{label}:** Не заполнено")

    # Отображаем статус заполнения слотов
    render_slot("Пункт отправления", current_graph_state.get("origin"))
    render_slot("Пункт назначения", current_graph_state.get("destination"))
    render_slot("Вес", current_graph_state.get("weight"), "кг")
    render_slot("Размер (S/M/L)", current_graph_state.get("size"))
    render_slot("Тариф (Standard/Express)", current_graph_state.get("tariff"))
    render_slot("Дата отправки", current_graph_state.get("ship_date"))

    # Раздел с результатами расчетов (появляется, когда нода calculator отработала)
    if current_graph_state.get("price"):
        st.markdown("---")
        st.markdown("### 📊 Итоговые расчеты:")
        st.metric(label="Расстояние", value=f"{current_graph_state.get('distance')} км")
        st.metric(label="Стоимость доставки", value=f"{current_graph_state.get('price')} руб.")
        st.metric(label="Дата прибытия", value=str(current_graph_state.get('arrival_date')))
        
    # Если зафиксирован отказ (Рим, перевес и т.д.)
    if current_graph_state.get("rejection_reason"):
        st.markdown("---")
        st.error(f"**Статус:** Отказ в обслуживании\n\n*{current_graph_state.get('rejection_reason')}*")

# Кнопка для сброса сессии и очистки памяти
if st.button("🔄 Очистить сессию и начать заново"):
    st.session_state.thread_id = str(uuid.uuid4())
    if "messages" in st.session_state:
        del st.session_state.messages
    st.rerun()
