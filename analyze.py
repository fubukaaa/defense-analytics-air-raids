"""
Defense Analytics — Повітряні тривоги в Україні (2022–2026)
══════════════════════════════════════════════════════════════
Метрика    : Total Daily Duration in Hours
Декомпозиція: Savitzky–Golay тренд + тижнева сезонність + залишок
Виходи     : decomposition.png, heatmap_attacks.png, консольний звіт
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy.signal import savgol_filter


CSV_PATH = Path("air_raids_ukraine.csv")
DAY_LABELS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"]

PALETTE = {
    "raw":      "#E63946",
    "trend":    "#1D3557",
    "seasonal": "#457B9D",
    "pos":      "#E63946",
    "neg":      "#2A9D8F",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "grid.linestyle":    "--",
    "grid.linewidth":    0.5,
})


# ═══════════════════════════════════════════════════════════════════════════════
# 1. ЗАВАНТАЖЕННЯ ТА ПІДГОТОВКА
# ═══════════════════════════════════════════════════════════════════════════════

def load_data(path: Path) -> pd.DataFrame:
    """
    Завантажує CSV, перевіряє наявність обов'язкових колонок і типи дат.
    Кидає SystemExit із зрозумілим повідомленням замість traceback.
    """
    if not path.exists():
        sys.exit(
            f"\n[ПОМИЛКА] Файл не знайдено: '{path.resolve()}'\n"
            f"  → Спочатку запустіть generate_data.py, щоб створити датасет.\n"
        )

    try:
        df = pd.read_csv(path, parse_dates=["start_time", "end_time"])
    except PermissionError:
        sys.exit(f"\n[ПОМИЛКА] Немає прав для читання файлу: '{path}'\n")
    except pd.errors.ParserError as exc:
        sys.exit(f"\n[ПОМИЛКА] Не вдалося розібрати CSV: {exc}\n")
    except Exception as exc:                          # несподівані збої
        sys.exit(f"\n[ПОМИЛКА] Завантаження провалилось: {exc}\n")

    required = {"alarm_id", "region", "start_time", "end_time"}
    missing  = required - set(df.columns)
    if missing:
        sys.exit(
            f"\n[ПОМИЛКА] У файлі відсутні колонки: {', '.join(sorted(missing))}\n"
            f"  Очікувані: {', '.join(sorted(required))}\n"
        )

    # Відкидаємо рядки з некоректними або відсутніми датами
    bad = df["end_time"] <= df["start_time"]
    if bad.any():
        print(f"[УВАГА] Відкинуто {bad.sum()} рядків із некоректним інтервалом.")
        df = df[~bad].copy()

    print(f"[OK] Завантажено {len(df):,} тривог "
          f"({df['start_time'].min().date()} — {df['end_time'].max().date()})")
    return df


def split_by_midnight(row: pd.Series) -> list[tuple]:
    """
    Розбиває одну тривогу на (date, hours) сегменти по датах.
    Тривога 23:00→02:00 дає [(день1, 1.0), (день2, 2.0)].
    """
    start: pd.Timestamp = row["start_time"]
    end:   pd.Timestamp = row["end_time"]

    midnights   = pd.date_range(
        start=start.normalize() + pd.Timedelta(days=1),
        end=end.normalize(),
        freq="D",
    )
    breakpoints = [start] + list(midnights) + [end]

    segments = []
    for i in range(len(breakpoints) - 1):
        hours = (breakpoints[i + 1] - breakpoints[i]).total_seconds() / 3600
        if hours > 0:
            segments.append((breakpoints[i].normalize().date(), hours))
    return segments


def build_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Агрегує тривоги у щоденну сумарну тривалість (год/день)."""
    rows = [
        {"date": date, "hours": hours, "region": row["region"]}
        for _, row in df.iterrows()
        for date, hours in split_by_midnight(row)
    ]
    segments = pd.DataFrame(rows)
    segments["date"] = pd.to_datetime(segments["date"])

    daily = (
        segments.groupby("date")["hours"]
        .sum()
        .rename("total_hours")
        .reset_index()
        .sort_values("date")
    )

    full_idx = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    daily = (
        daily.set_index("date")
        .reindex(full_idx, fill_value=0.0)
        .rename_axis("date")
        .reset_index()
    )
    return daily


# ═══════════════════════════════════════════════════════════════════════════════
# 2. STL-ДЕКОМПОЗИЦІЯ
# ═══════════════════════════════════════════════════════════════════════════════

def perform_decomposition(daily: pd.DataFrame, window: int = 91) -> pd.DataFrame:
    """
    Ручна STL-декомпозиція (аналог statsmodels.tsa.seasonal.STL):
      trend    = Savitzky–Golay (window, poly=3)
      seasonal = середнє відхилення по днях тижня після вилучення тренду
      residual = signal − trend − seasonal
    """
    y = daily["total_hours"].values.copy()
    n = len(y)

    win = window if window % 2 == 1 else window + 1   # вікно має бути непарним
    win = min(win, n if n % 2 == 1 else n - 1)

    trend    = savgol_filter(y, window_length=win, polyorder=3)
    detrend  = y - trend
    weekdays = daily["date"].dt.dayofweek.values

    seasonal = np.zeros(n)
    for wd in range(7):
        mask = weekdays == wd
        seasonal[mask] = detrend[mask].mean()

    daily = daily.copy()
    daily["trend"]    = trend
    daily["seasonal"] = seasonal
    daily["residual"] = y - trend - seasonal
    return daily


# ═══════════════════════════════════════════════════════════════════════════════
# 3. ВІЗУАЛІЗАЦІЯ
# ═══════════════════════════════════════════════════════════════════════════════

def plot_decomposition(daily: pd.DataFrame, out: str = "decomposition.png") -> None:
    """4-панельний графік STL-декомпозиції."""
    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    fig.suptitle(
        "STL-декомпозиція: Сумарна тривалість тривог (год/день)",
        fontsize=15, fontweight="bold", y=0.98,
    )
    x = daily["date"]

    panels = [
        ("total_hours", "Вихідний ряд  (Total Daily Hours)",
         "год/день", PALETTE["raw"],    "fill"),
        ("trend",       "Макро-тренд  (Savitzky–Golay, вікно 91 день)",
         "год",      PALETTE["trend"],  "line"),
        ("seasonal",    "Тижнева сезонність  (відхилення по днях тижня)",
         "год",      PALETTE["seasonal"], "bar"),
        ("residual",    "Залишок / шум  (непояснений сигнал)",
         "год",      None,              "residual"),
    ]

    for ax, (col, title, ylabel, color, style) in zip(axes, panels):
        v = daily[col]
        if style == "fill":
            ax.fill_between(x, v, alpha=0.25, color=color)
            ax.plot(x, v, lw=0.7, color=color)
        elif style == "line":
            ax.plot(x, v, lw=2.2, color=color)
            ax.fill_between(x, v, alpha=0.12, color=color)
        elif style == "bar":
            ax.bar(x, v, color=color, alpha=0.6, width=1.0)
            ax.axhline(0, color="black", lw=0.8, alpha=0.5)
        elif style == "residual":
            ax.fill_between(x, v, where=v >= 0, color=PALETTE["pos"], alpha=0.5,
                            label="Позитивний залишок")
            ax.fill_between(x, v, where=v < 0,  color=PALETTE["neg"], alpha=0.5,
                            label="Негативний залишок")
            ax.axhline(0, color="black", lw=0.8, alpha=0.5)
            ax.legend(fontsize=8, loc="upper right")

        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axes[-1].set_xlabel("Дата", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[OK] Збережено: {out}")
    plt.close(fig)


def plot_heatmap(df: pd.DataFrame, out: str = "heatmap_attacks.png") -> None:
    """Теплова карта: середня активність тривог (год/слот) за годиною та днем тижня."""
    rows = []
    for _, row in df.iterrows():
        start: pd.Timestamp = row["start_time"]
        end:   pd.Timestamp = row["end_time"]
        slot  = start.floor("h")
        while slot < end:
            slot_end = slot + pd.Timedelta(hours=1)
            overlap  = (min(end, slot_end) - max(start, slot)).total_seconds()
            if overlap > 0:
                rows.append({"weekday": slot.weekday(), "hour": slot.hour,
                             "active": overlap / 3600})
            slot = slot_end

    hm_df = pd.DataFrame(rows)
    pivot = (
        hm_df.groupby(["weekday", "hour"])["active"]
        .mean()
        .unstack("hour")
        .reindex(range(7))
    )

    fig, ax = plt.subplots(figsize=(16, 5))
    sns.heatmap(
        pivot, ax=ax, cmap="YlOrRd",
        linewidths=0.3, linecolor="#cccccc",
        annot=False,
        cbar_kws={"label": "Середня активність (год/слот)", "shrink": 0.7},
        yticklabels=DAY_LABELS,
    )
    ax.set_title(
        "Теплова карта атак — Година доби × День тижня\n"
        "(середня активність тривог у кожен годинний слот)",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_xlabel("Година доби", fontsize=11)
    ax.set_ylabel("День тижня", fontsize=11)
    ax.set_xticklabels(range(24), fontsize=9)
    ax.set_yticklabels(DAY_LABELS, rotation=0, fontsize=10)
    for h in [6, 12, 18]:
        ax.axvline(x=h, color="white", linewidth=2.0, alpha=0.7)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[OK] Збережено: {out}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. КОНСОЛЬНИЙ ЗВІТ
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary(df: pd.DataFrame, daily: pd.DataFrame) -> None:
    """Виводить структурований текстовий звіт у stdout."""

    # — Загальна тривалість усіх тривог ───────────────────────────────────────
    df["duration_h"] = (df["end_time"] - df["start_time"]).dt.total_seconds() / 3600
    total_hours = df["duration_h"].sum()
    total_days  = total_hours / 24

    # — Топ-3 найдовших тривоги ────────────────────────────────────────────────
    top3 = (
        df.nlargest(3, "duration_h")
        [["alarm_id", "region", "start_time", "duration_h"]]
        .reset_index(drop=True)
    )

    # — Найінтенсивніший день ──────────────────────────────────────────────────
    peak_row  = daily.loc[daily["total_hours"].idxmax()]
    peak_date = peak_row["date"].strftime("%d %B %Y")
    peak_val  = peak_row["total_hours"]

    # — Середнє по роках ───────────────────────────────────────────────────────
    daily_copy = daily.copy()
    daily_copy["year"] = daily_copy["date"].dt.year
    yearly = daily_copy.groupby("year")["total_hours"].mean().round(1)

    # — Форматування ───────────────────────────────────────────────────────────
    sep = "═" * 60
    print(f"\n{sep}")
    print("  ПІДСУМКОВИЙ ЗВІТ  /  Defense Analytics")
    print(sep)

    print(f"\n  {'Загальна тривалість тривог:':<36} {total_hours:>10,.1f} год")
    print(f"  {'(еквівалент):':<36} {total_days:>10,.1f} діб")

    print(f"\n{'─' * 60}")
    print("  ТОП-3 НАЙДОВШИХ ТРИВОГИ")
    print(f"{'─' * 60}")
    medals = ["🥇", "🥈", "🥉"]
    for i, r in top3.iterrows():
        dt_str = r["start_time"].strftime("%d.%m.%Y %H:%M")
        print(
            f"  {medals[i]}  #{int(r['alarm_id']):<6} | "
            f"{r['region']:<22} | {dt_str} | {r['duration_h']:.1f} год"
        )

    print(f"\n{'─' * 60}")
    print("  НАЙІНТЕНСИВНІШИЙ ДЕНЬ")
    print(f"{'─' * 60}")
    print(f"  📅  {peak_date}  —  {peak_val:.1f} год сумарної тривоги")

    print(f"\n{'─' * 60}")
    print("  СЕРЕДНЯ ДЕННА ТРИВАЛІСТЬ ПО РОКАХ (год/день)")
    print(f"{'─' * 60}")
    for year, val in yearly.items():
        bar_len = int(val / 2)
        bar = "█" * bar_len
        print(f"  {year}  {bar:<30}  {val:>5.1f} год")

    print(f"\n{sep}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# ТОЧКА ВХОДУ
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("\n╔══════════════════════════════════════════════╗")
    print("║   Air Raid Defense Analytics  v2.0          ║")
    print("╚══════════════════════════════════════════════╝\n")

    # 1. Завантаження
    df = load_data(CSV_PATH)

    # 2. Побудова денного ряду
    print("Будуємо денний часовий ряд (split через північ)...")
    daily = build_daily_series(df)
    print(f"[OK] Днів у ряді: {len(daily)}  |  "
          f"Середнє: {daily['total_hours'].mean():.1f} год/день\n")

    # 3. STL-декомпозиція
    print("Виконуємо STL-декомпозицію...")
    daily = perform_decomposition(daily)

    # 4. Графіки
    print("Будуємо графіки...")
    plot_decomposition(daily)
    plot_heatmap(df)

    # 5. Звіт
    print_summary(df, daily)


if __name__ == "__main__":
    main()
