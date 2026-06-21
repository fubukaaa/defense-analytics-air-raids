# Air Raid Alerts Time Series Analysis (Defense Analytics)

A production-ready Python tool designed for time series decomposition and pattern recognition of air raid alerts in Ukraine (2022–2026). Developed as a pet project demonstrating agentic AI engineering and robust architecture.

## Key Features
- **Midnight Crossover Split:** Avoids data distortion by precisely splitting multi-day alerts across midnight boundaries into separate daily hour allocations.
- **Custom Mathematical Engine:** Implements a standalone STL-like time series decomposition (Trend, Seasonal, Residual) using `NumPy`, `SciPy`, and a Savitzky–Golay filter, removing dependencies on heavy external frameworks like `statsmodels`.
- **Advanced Visualizations:** Generates comprehensive 4-panel decomposition charts and day-of-week/hour-of-day attack velocity heatmaps using `Seaborn`.
- **Production-Grade Architecture:** Features robust multi-scenario exception handling, strict CSV schema verification, and structured terminal reporting with ASCII bar charts.

## Repository Structure
- `generate_data.py` — Simulates a realistic, high-fidelity synthetic air raid dataset with built-in seasonal and nocturnal patterns.
- `analyze.py` — The core analytical module featuring data engineering, math decomposition, and visualization tracking.

## How to Run
1. Generate the dataset:
   ```bash
   python generate_data.py

