"""Данные занятия «Интерпретация результатов» (9 класс, Тема 3, Т3.Б2.5).

Скрипт для преподавателя. Собирает папку data/ рядом с собой:

    data/imu_trips.npz    240 поездок шаттла: signal (измерения × 6 каналов), label (маневр 0–5), trip (номер поездки)
    data/soc_series.csv   заряд батареи по минутам за 40 дней; берется готовым из общих материалов

Источник – материалы Темы 3 из папки Т3.Общие_материалы:

    python prepare_data.py
        папка ищется в ../../Т3.Общие_материалы (так лежат материалы темы у преподавателя);

    python prepare_data.py --common "путь к папке Т3.Общие_материалы" [--seed 2026]

Нужен numpy, работа занимает около минуты.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")      # русский текст выводится и при перенаправлении в файл
    ap = argparse.ArgumentParser(description="Данные занятия Т3.Б2.5")
    ap.add_argument("--common", default=str(HERE.parent.parent / "Т3.Общие_материалы"),
                    help="папка Т3.Общие_материалы с synth_telemetry.py")
    ap.add_argument("--seed", type=int, default=None, help="зерно генератора (по умолчанию как в репозитории)")
    a = ap.parse_args()
    common = Path(a.common)
    if not (common / "synth_telemetry.py").exists():
        sys.exit(f"не найден synth_telemetry.py в папке {common}")
    sys.path.insert(0, str(common))
    import synth_telemetry as st
    seed = st.SEED if a.seed is None else a.seed
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    data, meta = st.make_imu_trips(seed + 1)          # то же зерно, что у генератора общих материалов
    np.savez_compressed(out / "imu_trips.npz", signal=data["signal"].astype(np.float16), label=data["label"], trip=data["trip"])
    print("imu_trips.npz:", len(data["label"]), "измерений,", len(meta), "поездок")
    shutil.copy(common / "data" / "soc_series.csv", out / "soc_series.csv")
    print("soc_series.csv: скопирован")


if __name__ == "__main__":
    main()
