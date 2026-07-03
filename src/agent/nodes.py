import os
from datetime import datetime
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import Optional
from src.agent.state import AgentState
from src.agent.tools import get_distance, calculate_price, calculate_delivery_date, distance_matrix
from langchain_core.messages import AIMessage
from dotenv import load_dotenv

load_dotenv()
groq_api_key = os.environ["GROQ_API_KEY"]

# 1. Описываем схему данных (остается прежней)
class ExtractedInfo(BaseModel):
    origin: Optional[str] = Field(None, description="Город отправления (с заглавной буквы, например 'Москва')")
    destination: Optional[str] = Field(None, description="Город назначения (с заглавной буквы, например 'Сочи')")
    weight: Optional[float] = Field(None, description="Вес посылки в килограммах")
    size: Optional[str] = Field(None, description="Размер посылки: СТРОГО 'S', 'M' или 'L'.")
    tariff: Optional[str] = Field("Standard", description="Тариф: 'Standard' или 'Express'. По умолчанию 'Standard'")
    ship_date: Optional[str] = Field(None, description="Дата отправки в формате YYYY-MM-DD")
    rejection_reason: Optional[str] = Field(None, description="Причина отказа, если вес > 10 кг или размеры превышают L (сумма сторон > 120 см)")

# 2. Нода валидации и сбора слотов под ChatGroq
def validator_node(state: AgentState):
    # Инициализируем LLM (api_key лучше убрать в .env как GROQ_API_KEY, но можно и явно)
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=groq_api_key
    )

    update = {
        "rejection_reason": None 
    }
    # Получаем текущую дату в реальном времени (например, '2026-07-03')
    current_date_str = datetime.now().strftime("%Y-%m-%d")
    
    # Привязываем нашу Pydantic схему как инструмент и принудительно заставляем модель вызвать его (tool_choice)
    llm_with_tools = llm.bind_tools([ExtractedInfo], tool_choice={"type": "function", "function": {"name": "ExtractedInfo"}}
)
    
    system_prompt = f"""Ты — интеллектуальный ассистент службы доставки. Твоя единственная задача — вызвать инструмент 'ExtractedInfo', заполнив его аргументы на основе диалога. Ты не умеешь читать файлы или программировать. Твой единственный инструмент — 'ExtractedInfo'.
    
    ВАЖНОЕ ПРАВИЛО ДЛЯ ДАТЫ (ship_date):
    Сегодняшняя дата (СЕГОДНЯ): {current_date_str}.
    Если пользователь использует относительные указания времени, такие как "сегодня", "завтра", "послезавтра", "в этот четверг", ты ОБЯЗАН САМ вычислить точную календарную дату на основе сегодняшнего дня ({current_date_str}) и записать её в формате YYYY-MM-DD. 
    Никогда не пиши слова "завтра" или "понедельник" в поле ship_date.

    ПРАВИЛА ОПРЕДЕЛЕНИЯ РАЗМЕРА (size):
    - S: если сумма трех измерений <= 50 см И вес <= 2 kg
    - M: если сумма трех измерений <= 80 см И вес <= 5 kg
    - L: если сумма трех измерений <= 120 см И вес <= 10 kg
    
    ПРАВИЛА ОТКАЗА:
    Если вес > 10 kg или габариты превышают рамки размера L (сумма > 120 см), заполни поле 'rejection_reason' текстом:
    "Вес Вашей посылки превышает максимально допустимый для данного сервиса. К сожалению мы не сможем осуществить ее доставку."
    
    Есть два тарифа Standard и Express - опция быстрой доставки. Это нужно учитывать в расчете и можно уточнять у клиента.

    Если каких-то данных в тексте нет, оставь соответствующие поля в инструменте None."""

    messages = [{"role": "system", "content": system_prompt}] + state["messages"]
    
    # Вызываем модель
    response = llm_with_tools.invoke(messages)
    
    update = {"rejection_reason": None}

    # Извлекаем данные из аргументов вызова инструмента (tool_calls)
    if response.tool_calls:
        tool_call = response.tool_calls[0]
        args = tool_call["args"]
        
        for field in ["origin", "destination", "weight", "size", "tariff", "ship_date", "rejection_reason"]:
            if field in args and args[field] is not None:
                update[field] = args[field]

    # ---- ВАЛИДАЦИЯ маршрута -----
    # Берем то, что уже было в state, или то, что только что извлекла модель
    origin = update.get("origin") or state.get("origin")
    destination = update.get("destination") or state.get("destination")

    # Вытаскиваем уникальные списки городов из ключей pkl-матрицы
    allowed_origins = {k[0] for k in distance_matrix.keys()}
    allowed_destinations = {k[1] for k in distance_matrix.keys()}

    reject_msg = "К сожалению мы не осуществляем доставку в данном направлении."

    # Если указан пункт отправления, проверяем, возим ли мы из него в принципе
    if origin and origin.strip().title() not in allowed_origins:
        return {
            "rejection_reason": reject_msg,
            "origin": None,       # СТИРАЕМ ошибочный город из State!
            "destination": None,  # СТИРАЕМ на всякий случай
            "messages": [AIMessage(content=reject_msg)]
        }

    # Проверяем destination
    if destination and destination.strip().title() not in allowed_destinations:
        return {
            "rejection_reason": reject_msg,
            "origin": None,
            "destination": None,  # СТИРАЕМ ошибочный город из State!
            "messages": [AIMessage(content=reject_msg)]
        }

    # Проверяем маршрут целиком
    if origin and destination:
        key = (origin.strip().title(), destination.strip().title())
        if key not in distance_matrix:
            return {
                "rejection_reason": reject_msg,
                "origin": None,
                "destination": None,
                "messages": [AIMessage(content=reject_msg)]
            }
        
    return update

    # 3. Если указаны ОБА города, проверяем существование конкретной пары (маршрута)
    if origin and destination:
        key = (origin.strip().title(), destination.strip().title())
        if key not in distance_matrix:
            print(f"[DEBUG]: Маршрут {key} отсутствует в базе!")
            update["rejection_reason"] = reject_msg
            update["messages"] = [AIMessage(content=reject_msg)]
         
    return update

# 3. Нода калькулятора (остается без изменений)
def calculator_node(state: AgentState):
    origin = state.get("origin")
    destination = state.get("destination")
    size = state.get("size")
    tariff = state.get("tariff") or "Standard"
    ship_date = state.get("ship_date")
    
    if not (origin and destination and size and ship_date):
        raise ValueError(f"Критическая ошибка: Нода калькулятора вызвана с неполными данными. State: {state}")
    
    dist = get_distance(origin, destination)
    
    if dist is None:
        reject_msg = "К сожалению мы не осуществляем доставку в данном направлении."
        return {
            "rejection_reason": reject_msg,
            "messages": [AIMessage(content=reject_msg)]
        }
        
    price = calculate_price(size, dist, tariff)
    days, arrival_date_ru, ship_date_ru = calculate_delivery_date(ship_date, dist, tariff)
    
    success_msg = (
        f"Приблизительная стоимость доставки из г. {origin} в г. {destination}:\n"
        f"- Размер посылки: {size} (Тариф: {tariff})\n"
        f"- Стоимость: {price} руб.\n"
        f"- Срок доставки: {days} раб. дн.\n"
        f"- Расчетная дата отправки: {ship_date_ru}\n"
        f"- Ожидаемая дата доставки: {arrival_date_ru}"
    )
    
    return {
        "distance": dist,
        "price": price,
        "delivery_days": days,
        "arrival_date": arrival_date_ru,
        "messages": [AIMessage(content=success_msg)]
    }

# 4. Нода уточнения данных (тоже переводим на ChatGroq)
def ask_missing_node(state: AgentState):
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.4,
        api_key=groq_api_key
    )
    
    required = {
        "origin": "город отправления",
        "destination": "город назначения",
        "weight": "вес посылки",
        "size": "размеры или габариты посылки (длина, ширина, высота)",
        "ship_date": "планируемую дату отправки"
    }
    missing = [rus for eng, rus in required.items() if state.get(eng) is None]
    
    prompt = f"""Ты вежливый оператор доставки. Клиент хочет рассчитать доставку. 
    Нам сейчас не хватает следующих данных: {', '.join(missing)}.
    Задай пользователю вежливый вопрос, чтобы узнать эти параметры. Не спрашивай всё сухо списком, сформулируй живой текст.
    Есть два тарифа Standard и Express - опция быстрой доставки. Это нужно учитывать в расчете и можно уточнять у клиента."""
    
    response = llm.invoke([{"role": "system", "content": prompt}] + state["messages"])
    return {"messages": [response]}