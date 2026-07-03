import math
import pickle
import os
import pandas as pd
from datetime import date

# Загружаем дистанции относительно корня проекта (notebooks/distances.pkl)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKL_PATH = os.path.join(BASE_DIR, "notebooks", "distances.pkl")

with open(PKL_PATH, "rb") as f:
    distance_matrix = pickle.load(f)

# Твои коэффициенты
tarif_coeff = {"Standard": 1.0, "Express": 1.5}
time_coeff = {"Standard": 1.0, "Express": 0.7}
min_fare = {"S": 400, "M": 600, "L": 800}

def get_distance(origin: str, destination: str):
    # Приводим к единому регистру для надежности словаря
    key = (origin.strip().title(), destination.strip().title())
    return distance_matrix.get(key, None)

def calculate_price(size: str, distance: int, tariff: str) -> float:
    segments = math.ceil(distance / 500)
    price = min_fare[size] + segments * 200 * tarif_coeff[tariff]
    return round(price)



# Словарь для склонения месяцев на русском языке
MONTHS_RU = {
    1: "января", 2: "февраля", 3: "марта", 4: "апреля", 
    5: "мая", 6: "июня", 7: "июля", 8: "августа", 
    9: "сентября", 10: "октября", 11: "ноября", 12: "декабря"
}

WEEKDAYS_RU = {
    0: "Пн.",
    1: "Вт.",
    2: "Ср.",
    3: "Чт.",
    4: "Пт.",
    5: "Сб.",
    6: "Вс.",
}


def format_date_to_ru(date_obj) -> str:
    """Вспомогательная функция для перевода даты в формат 'ДД месяца ГГГГ г.'"""
    # date_obj может быть строкой, Timestamp или datetime.date
    ts = pd.Timestamp(date_obj)
    day = ts.day
    month_str = MONTHS_RU[ts.month]
    year = ts.year
    # Добавляем ведущий ноль для дней (например, 04 вместо 4)
    day_str = f"{day:02d}" 
    return f"{day_str} {month_str} {year} г."


def calculate_delivery_date(ship_date: str, distance: int, tariff: str):
    max_days_by_tariff = {
        "Standard": 7,
        "Express": 4   # Экспресс гарантированно прилетит быстрее
    }
    
    # Твой базовый расчет по формуле 500 км = 1 день с учетом коэффициента скорости
    calculated_days = math.ceil((distance / 500) * time_coeff[tariff])
    
    # Применяем потолок: берем минимальное из рассчитанного и максимального для этого тарифа
    limit = max_days_by_tariff.get(tariff, 7)
    delivery_work_days = min(calculated_days, limit)

    ship_date_ts = pd.Timestamp(ship_date)
    
    # Считаем дату доставки по рабочим дням
    delivery_date_ts = ship_date_ts + pd.offsets.BusinessDay(delivery_work_days)

    ship_weekday = WEEKDAYS_RU[ship_date_ts.weekday()]
    arrival_weekday = WEEKDAYS_RU[delivery_date_ts.weekday()]
    
    # Форматируем обе даты в красивый русский вид
    ship_date_ru = f"{format_date_to_ru(ship_date_ts)} ({ship_weekday})"
    arrival_date_ru = f"{format_date_to_ru(delivery_date_ts)} ({arrival_weekday})"
    
    # Возвращаем дни, красивую дату прибытия и красивую дату отправки
    return int(delivery_work_days), arrival_date_ru, ship_date_ru