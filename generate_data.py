"""
Генератор реалістичних даних про повітряні тривоги в Україні (2022–2026).

Закономірності, закладені в дані:
- Сезонні піки: осінь/зима (обстріли енергетики), спад влітку
- Добові піки: нічний час (01:00–05:00) та ранковий (06:00–09:00)
- Регіональні відмінності: прикордонні та промислові регіони під більшим ударом
- Ескалація 2022–2023, певна стабілізація 2024–2026
- "Хвилі" масових атак — кластери подій протягом кількох годин
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ── Відтворюваність ───────────────────────────────────────────────────────────
rng = np.random.default_rng(42)

# ── Регіони та їх відносна вага під ударами ──────────────────────────────────
REGIONS = {
    "Київська":        1.6,
    "Харківська":      2.2,
    "Запорізька":      2.0,
    "Херсонська":      1.9,
    "Донецька":        2.5,
    "Луганська":       2.3,
    "Дніпропетровська":1.7,
    "Миколаївська":    1.8,
    "Одеська":         1.5,
    "Сумська":         1.8,
    "Чернігівська":    1.4,
    "Житомирська":     0.9,
    "Вінницька":       0.8,
    "Полтавська":      1.1,
    "Кіровоградська":  0.7,
    "Черкаська":       0.7,
    "Хмельницька":     0.7,
    "Тернопільська":   0.5,
    "Рівненська":      0.6,
    "Волинська":       0.5,
    "Львівська":       0.8,
    "Івано-Франківська":0.6,
    "Чернівецька":     0.5,
    "Закарпатська":    0.3,
}

region_names  = list(REGIONS.keys())
region_probs  = np.array(list(REGIONS.values()))
region_probs  = region_probs / region_probs.sum()

# ── Часовий діапазон ──────────────────────────────────────────────────────────
START_DATE = datetime(2022, 2, 24)   # початок повномасштабного вторгнення
END_DATE   = datetime(2026, 6, 1)

# ── Базова інтенсивність по роках ─────────────────────────────────────────────
YEAR_INTENSITY = {2022: 1.8, 2023: 1.5, 2024: 1.2, 2025: 1.0, 2026: 0.9}

def season_factor(month: int) -> float:
    """Осінь/зима — піки атак на енергетику; літо — спад."""
    factors = {1:1.3, 2:1.2, 3:1.1, 4:0.9, 5:0.8, 6:0.7,
               7:0.7, 8:0.8, 9:1.0, 10:1.2, 11:1.4, 12:1.5}
    return factors[month]

def hour_factor(hour: int) -> float:
    """Нічні та ранкові пікові години."""
    if   1 <= hour <= 5:  return 2.5   # глибока ніч — головний пік
    elif 6 <= hour <= 9:  return 1.8   # ранковий пік
    elif 10 <= hour <= 13: return 0.8
    elif 14 <= hour <= 17: return 0.6
    elif 18 <= hour <= 21: return 1.0  # вечірній підйом
    else:                  return 1.5  # пізній вечір

# ── Тривалість тривоги (хвилини) ──────────────────────────────────────────────
def alarm_duration_minutes() -> int:
    """Від 15 хв до ~5 год; більшість 30–90 хв. Lognormal."""
    mu, sigma = np.log(60), 0.8
    minutes = int(rng.lognormal(mu, sigma))
    return max(15, min(minutes, 320))

# ── Генерація масових хвиль ───────────────────────────────────────────────────
def generate_wave_times(base_dt: datetime, n_regions: int) -> list[datetime]:
    """Масова атака: кілька регіонів у вікні ±90 хвилин."""
    offsets = rng.integers(-90, 91, size=n_regions)
    return [base_dt + timedelta(minutes=int(o)) for o in offsets]

# ── Головний генератор ────────────────────────────────────────────────────────
records = []
alarm_id = 1
current = START_DATE

while current < END_DATE:
    year  = current.year
    month = current.month

    base_rate = YEAR_INTENSITY.get(year, 1.0) * season_factor(month)

    # Середня кількість "подій" за день (1 подія = 1–24 регіони одночасно)
    daily_events = max(0, int(rng.poisson(base_rate * 3)))

    for _ in range(daily_events):
        # Час початку події з урахуванням добового профілю
        hour = int(rng.choice(
            range(24),
            p=np.array([hour_factor(h) for h in range(24)]) /
              sum(hour_factor(h) for h in range(24))
        ))
        minute = int(rng.integers(0, 60))
        base_dt = current.replace(hour=hour, minute=minute, second=0)

        # Визначаємо кількість одночасно охоплених регіонів
        is_mass_attack = rng.random() < 0.25   # 25% — масові атаки
        if is_mass_attack:
            n_hit = int(rng.integers(5, min(15, len(region_names)) + 1))
        else:
            n_hit = int(rng.integers(1, 4))

        hit_regions = rng.choice(region_names, size=n_hit, replace=False, p=region_probs)

        if is_mass_attack:
            starts = generate_wave_times(base_dt, n_hit)
        else:
            starts = [base_dt] * n_hit

        for region, start_dt in zip(hit_regions, starts):
            # Не виходимо за межі діапазону
            if start_dt >= END_DATE:
                continue
            duration   = alarm_duration_minutes()
            end_dt     = start_dt + timedelta(minutes=duration)

            records.append({
                "alarm_id":   alarm_id,
                "region":     region,
                "start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time":   end_dt.strftime("%Y-%m-%d %H:%M:%S"),
            })
            alarm_id += 1

    current += timedelta(days=1)

# ── Зберігаємо CSV ────────────────────────────────────────────────────────────
df = pd.DataFrame(records).sort_values("start_time").reset_index(drop=True)
df["alarm_id"] = range(1, len(df) + 1)   # переіндексуємо після сортування

output_path = "air_raids_ukraine.csv"
df.to_csv(output_path, index=False, encoding="utf-8")

print(f"✅ Файл збережено: {output_path}")
print(f"   Рядків: {len(df):,}")
print(f"   Діапазон: {df['start_time'].min()} — {df['start_time'].max()}")
print(f"\n   Топ-5 областей за кількістю тривог:")
print(df["region"].value_counts().head())
