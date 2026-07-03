from typing import Annotated, TypedDict, Optional
import operator
from langchain_core.messages import AnyMessage

class AgentState(TypedDict):
    # История переписки (накапливается)
    messages: Annotated[list[AnyMessage], operator.add]
    
    # Слоты для извлечения (Slot Filling)
    origin: Optional[str]
    destination: Optional[str]
    weight: Optional[float]
    size: Optional[str]      # S, M, L
    tariff: Optional[str]    # Standard, Express
    ship_date: Optional[str] # ГГГГ-ММ-ДД
    
    # Результаты вычислений (заполняются в ноде расчетов)
    distance: Optional[int]
    price: Optional[float]
    delivery_days: Optional[int]
    arrival_date: Optional[str]
    
    # Флаг ошибки / отказа
    rejection_reason: Optional[str]