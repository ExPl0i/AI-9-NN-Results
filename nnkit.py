"""nnkit – общий модуль Темы 3 «Анализ данных при помощи искусственных нейронных сетей» (9 класс).

Здесь лежат готовые функции, которые ученики уже написали сами на прошлых занятиях (эталоны), и общие помощники:
загрузка данных самописца, рисунки. Модуль копируется в репозиторий каждого занятия и растет от занятия к занятию.
Если своя функция прошлого занятия не работает, берите эталон отсюда; можно подставить и свою.
Занятия: таблица участков пути (Т3.Б1.1), окна датчиков движения и одномерная свертка (Т3.Б1.2),
ряд заряда батареи, наивные прогнозы и рекуррентные сети (Т3.Б1.3), автокодировщик и поиск
неисправностей датчика (Т3.Б1.4), сравнение архитектур (Т3.Б1.5), обратное распространение (Т3.Б2.1), оптимизаторы (Т3.Б2.2),
журнал опытов и проверки перед обучением (Т3.Б2.3), подбор гиперпараметров (Т3.Б2.4), интерпретация результатов (Т3.Б2.5).

У каждого эталона в описании указано, на каком занятии его писали сами.
"""
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ======================================================================== общие помощники
SURFACES = ["сухой асфальт", "мокрый асфальт", "грунт", "снег и лед"]
NUMERIC = ["speed", "vib_front", "vib_rear", "vib_hf", "slip", "air_temp", "road_temp", "humidity", "lidar_intensity",
           "camera_brightness", "cabin_noise"]
TIME_OF_DAY = ["день", "сумерки", "ночь"]
N_SEGMENTS, N_SHUTTLES = 240, 12


def set_seed(seed=42):
    """Одно зерно для random, NumPy и PyTorch: опыт повторяется число в число."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def show_fig(fig, name):
    """Сохранить рисунок в PNG и показать его в ноутбуке (работает и без интерактивного вывода matplotlib)."""
    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    fig.tight_layout()
    fig.savefig(name, dpi=100)
    plt.close(fig)
    display(Image(name))


# ======================================================================== таблица участков пути (Т3.Б1.1)
def load_road_table(path):
    """Таблица участков пути `road_table.csv` в виде DataFrame pandas."""
    import pandas as pd
    return pd.read_csv(Path(path))


class TablePrep:
    """Подготовка таблицы для сети. Эталон задания Т3 занятия Т3.Б1.1 (там пишем сами).

    fit(train) запоминает медианы и средние со стандартными отклонениями числовых признаков только по обучающей части.
    transform(df) возвращает словарь тензоров: x – 11 стандартизованных датчиков, дворники (0/1), зимние шины (0/1)
    и время суток прямым кодированием (3 столбца), всего 16 столбцов; segment и shuttle – номера для векторных
    представлений; y – номер класса покрытия.
    """

    def fit(self, train):
        self.median = train[NUMERIC].median()
        filled = train[NUMERIC].fillna(self.median)
        self.mean = filled.mean()
        self.std = filled.std()
        return self

    def transform(self, df):
        num = ((df[NUMERIC].fillna(self.median) - self.mean) / self.std).to_numpy(np.float32)
        wipers = (df["wipers"] == "вкл").to_numpy(np.float32)[:, None]
        tires = (df["tires"] == "зимние").to_numpy(np.float32)[:, None]
        tod = np.stack([(df["time_of_day"] == v).to_numpy(np.float32) for v in TIME_OF_DAY], axis=1)
        out = {"x": torch.from_numpy(np.concatenate([num, wipers, tires, tod], axis=1)),
               "segment": torch.tensor(df["segment"].to_numpy(), dtype=torch.int64),
               "shuttle": torch.tensor(df["shuttle"].to_numpy(), dtype=torch.int64)}
        if "surface" in df:
            out["y"] = torch.tensor(df["surface"].map(SURFACES.index).to_numpy(), dtype=torch.int64)
        return out


class TabularNet(nn.Module):
    """Полносвязная сеть с векторными представлениями участка и шаттла. Эталон задания Т4 занятия Т3.Б1.1.

    Таблицы представлений начинаются с маленьких случайных чисел (стандартное отклонение 0,1, а не 1, как по умолчанию
    в PyTorch): иначе начальный шум больше того, что сеть успевает выучить по 35 строкам на участок.
    """

    def __init__(self, n_num=16, n_classes=4, d_segment=8, d_shuttle=3, hidden=64, init_std=0.1):
        super().__init__()
        self.segment = nn.Embedding(N_SEGMENTS, d_segment)
        self.shuttle = nn.Embedding(N_SHUTTLES, d_shuttle)
        if init_std is not None:
            nn.init.normal_(self.segment.weight, std=init_std)
            nn.init.normal_(self.shuttle.weight, std=init_std)
        self.body = nn.Sequential(
            nn.Linear(n_num + d_segment + d_shuttle, hidden), nn.ReLU(),
            nn.Linear(hidden, 32), nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x, segment, shuttle):
        return self.body(torch.cat([x, self.segment(segment), self.shuttle(shuttle)], dim=1))


# ======================================================================== обучение (Т3.Б1.1)
def count_params(model):
    """Число обучаемых параметров модели. Эталон задания Т2 занятия Т3.Б1.1."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _to(batch, device):
    return [b.to(device) for b in batch]


def fit(model, train_dl, val_dl, loss_fn, opt, epochs, metric=None, device="cpu", verbose=False):
    """Цикл обучения. Эталон задания Т1 занятия Т3.Б1.1.

    Пакет загрузчика – кортеж (входы..., ответы): все элементы, кроме последнего, передаются в model(*входы).
    Возвращает журнал: список словарей по эпохам с ключами epoch, train_loss, val_loss и val_metric.
    train_loss и val_loss – средние потери на пример (потери пакета умножаются на его размер).
    metric(y_true, y_pred) получает массивы NumPy: верные классы и предсказанные классы.
    """
    model.to(device)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in train_dl:
            *inputs, y = _to(batch, device)
            loss = loss_fn(model(*inputs), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        train_loss = total / n
        model.eval()
        total, n, ys, ps = 0.0, 0, [], []
        with torch.no_grad():
            for batch in val_dl:
                *inputs, y = _to(batch, device)
                out = model(*inputs)
                total += loss_fn(out, y).item() * len(y)
                n += len(y)
                ys.append(y.cpu())
                ps.append(out.argmax(dim=1).cpu())
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": total / n}
        if metric is not None:
            row["val_metric"] = metric(torch.cat(ys).numpy(), torch.cat(ps).numpy())
        history.append(row)
        if verbose:
            print(row)
    return history


def predict(model, dl, device="cpu"):
    """Предсказанные классы и вероятности по загрузчику (ответы в пакете, если есть, пропускаются)."""
    model.eval().to(device)
    classes, probs = [], []
    with torch.no_grad():
        for batch in dl:
            *inputs, _ = _to(batch, device)
            p = F.softmax(model(*inputs), dim=1).cpu()
            probs.append(p)
            classes.append(p.argmax(dim=1))
    return torch.cat(classes).numpy(), torch.cat(probs).numpy()


# ======================================================================== датчики движения (Т3.Б1.2)
FS = 50                                                  # измерений в секунду
IMU_CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]      # ускорение, м/с²; угловая скорость, рад/с
MANEUVERS = ["прямо", "поворот налево", "поворот направо", "торможение", "разгон", "неровность"]


def load_imu(path):
    """Поездки с датчиком движения: словарь signal (N, 6) float32, label (N,) – маневр каждого измерения, trip (N,)."""
    d = np.load(Path(path))
    return {"signal": d["signal"].astype(np.float32), "label": d["label"].astype(np.int64), "trip": d["trip"].astype(np.int64)}


def make_windows(signal, labels, trips, length=100, step=25):
    """Окна сигнала. Эталон задания С1 занятия Т3.Б1.2.

    Окно не пересекает границу поездки. Возвращает три массива. X: окна формы (окон, 6, length), float32,
    каналы как у Conv1d. y: метка среднего измерения окна (labels[start + length // 2]). t: номер поездки окна.
    """
    X, y, t = [], [], []
    bounds = np.r_[0, np.nonzero(np.diff(trips))[0] + 1, len(trips)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        for s in range(a, b - length + 1, step):
            X.append(signal[s:s + length].T)
            y.append(labels[s + length // 2])
            t.append(trips[s])
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64), np.array(t)


def split_by_trip(t, shares=(0.6, 0.2, 0.2), seed=0):
    """Часть каждого окна по его поездке: 0 обучение, 1 проверка, 2 тест. Эталон задания С2 занятия Т3.Б1.2.

    Поездки (а не окна) перемешиваются генератором np.random.default_rng(seed); первые 60 % поездок идут в обучение,
    следующие 20 % в проверку, остальные в тест. Все окна одной поездки попадают в одну часть.
    """
    trips = np.unique(t)
    order = np.random.default_rng(seed).permutation(trips)
    n0 = int(round(shares[0] * len(trips)))
    n1 = n0 + int(round(shares[1] * len(trips)))
    part_of = {int(k): (0 if i < n0 else 1 if i < n1 else 2) for i, k in enumerate(order)}
    return np.array([part_of[int(k)] for k in t])


def channel_stats(X):
    """Среднее и стандартное отклонение каждого канала по всем окнам и всем моментам времени (формы (1, 6, 1))."""
    return X.mean(axis=(0, 2), keepdims=True), X.std(axis=(0, 2), keepdims=True)


def window_features(X):
    """Ручные признаки окна: среднее, разброс, минимум, максимум, размах, энергия (средний квадрат) каждого канала.
    Эталон задания С3 занятия Т3.Б1.2. Возвращает (окон, 36): сначала 6 средних, затем 6 разбросов и так далее."""
    mn, mx = X.min(axis=2), X.max(axis=2)
    return np.concatenate([X.mean(axis=2), X.std(axis=2), mn, mx, mx - mn, (X ** 2).mean(axis=2)], axis=1)


def conv_out_len(n, k, stride=1, padding=0, dilation=1):
    """Длина выхода Conv1d или MaxPool1d. Эталон задания С4 занятия Т3.Б1.2."""
    return (n + 2 * padding - dilation * (k - 1) - 1) // stride + 1


def receptive_field(layers):
    """Рецептивное поле нейрона последнего слоя: сколько измерений входа он видит. Эталон задания С4 занятия Т3.Б1.2.

    layers – список (k, stride, dilation) слоев по порядку; подвыборка MaxPool1d(2) записывается как (2, 2, 1).
    """
    r, jump = 1, 1
    for k, stride, dilation in layers:
        r += (k - 1) * dilation * jump
        jump *= stride
    return r


class ManeuverCNN(nn.Module):
    """Одномерная сверточная сеть для окна датчиков движения. Эталон задания С5 занятия Т3.Б1.2.

    Три свертки с ядром 5, между ними подвыборка 2, затем глобальная подвыборка по максимуму во времени
    и полносвязный слой на 6 маневров. При width=16 – 13 782 параметра, рецептивное поле 32 измерения.
    """

    def __init__(self, width=16, n_classes=6, k=5, dilation=1):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv1d(6, w, k, dilation=dilation), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(w, 2 * w, k, dilation=dilation), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(2 * w, 4 * w, k, dilation=dilation), nn.ReLU(),
        )
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Linear(4 * w, n_classes)

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))


# ======================================================================== ряд заряда батареи (Т3.Б1.3)
SOC_FEATURES = ["soc", "speed", "slope", "air_temp", "passengers", "heating"]   # заряд, скорость, уклон, температура, пассажиры, отопление
LAP = 14                                                 # минут на один круг маршрута


def load_soc(path):
    """Ряд самописца по минутам `soc_series.csv` в виде DataFrame pandas: 40 дней по 960 минут (06:00–21:59)."""
    import pandas as pd
    return pd.read_csv(Path(path))


def time_split(day, n_train=28, n_val=6):
    """Разбиение по времени. Эталон задания Р1 занятия Т3.Б1.3.

    day – номер дня каждой строки. Первые n_train дней – часть 0 (обучение), следующие n_val – часть 1 (проверка),
    остальные – часть 2 (тест). Дни не перемешиваются: будущее не попадает в обучение.
    """
    days = np.unique(day)
    first_val, first_test = days[n_train], days[n_train + n_val]
    return np.where(day < first_val, 0, np.where(day < first_test, 1, 2))


def forecast_windows(values, day, history=60, horizon=10):
    """Окна «история – прогноз» внутри одного дня, шаг 1 минута. Эталон задания Р1 занятия Т3.Б1.3.

    values – массив (строк, признаков), заряд в столбце 0. Возвращает X (окон, history, признаков), Y (окон, horizon) –
    заряд в следующие horizon минут, и d (окон,) – день окна.
    """
    X, Y, d = [], [], []
    for k in np.unique(day):
        v = values[day == k]
        for s in range(len(v) - history - horizon + 1):
            X.append(v[s:s + history])
            Y.append(v[s + history:s + history + horizon, 0])
            d.append(k)
    return np.stack(X).astype(np.float32), np.stack(Y).astype(np.float32), np.array(d)


def naive_forecast(X, kind="last", horizon=10, k=5, lap=LAP):
    """Прогноз заряда без обучения. Эталон задания Р2 занятия Т3.Б1.3. Возвращает (окон, horizon).

    last – последнее значение истории; slope – продолжить средний наклон последних k минут;
    lap – повторить изменения заряда, которые были один круг (lap минут) назад.
    """
    soc = X[:, :, 0]
    last = soc[:, -1:]
    steps = np.arange(1, horizon + 1)
    if kind == "last":
        return np.repeat(last, horizon, axis=1)
    if kind == "slope":
        return last + (last - soc[:, [-1 - k]]) / k * steps
    if kind == "lap":
        n = soc.shape[1]
        return last + soc[:, n - lap:n - lap + horizon] - soc[:, [n - 1 - lap]]
    raise ValueError(f"неизвестный вид прогноза: {kind}")


def mae(y_true, y_pred):
    """Средняя абсолютная ошибка в единицах ряда. Эталон задания Р2 занятия Т3.Б1.3."""
    return float(np.abs(np.asarray(y_true) - np.asarray(y_pred)).mean())


def mase(y_true, y_pred, y_naive):
    """Ошибка модели, деленная на ошибку наивного прогноза на тех же окнах. Эталон задания Р2 занятия Т3.Б1.3.

    Меньше 1 – модель лучше наивного прогноза, больше 1 – хуже. В исходной статье Хайндмана и Келера ошибка модели
    делится на ошибку прогноза «последнее значение» на обучающей части; здесь знаменатель считается на тех же окнах.
    """
    return mae(y_true, y_pred) / mae(y_true, y_naive)


class MyGRUCell(nn.Module):
    """Ячейка GRU из двух полносвязных слоев. Эталон задания Р3 занятия Т3.Б1.3.

    Порядок частей как у nn.GRUCell: вентиль сброса r, вентиль обновления z, новая память n.
    """

    def __init__(self, n_in, hidden):
        super().__init__()
        self.x2h = nn.Linear(n_in, 3 * hidden)
        self.h2h = nn.Linear(hidden, 3 * hidden)

    def forward(self, x, h):
        xr, xz, xn = self.x2h(x).chunk(3, dim=1)
        hr, hz, hn = self.h2h(h).chunk(3, dim=1)
        r = torch.sigmoid(xr + hr)
        z = torch.sigmoid(xz + hz)
        n = torch.tanh(xn + r * hn)
        return (1 - z) * n + z * h


def rnn_params(kind, n_in, hidden):
    """Число параметров рекуррентного слоя PyTorch: rnn, gru или lstm. Эталон задания Р4 занятия Т3.Б1.3."""
    blocks = {"rnn": 1, "gru": 3, "lstm": 4}[kind]
    return blocks * (hidden * n_in + hidden * hidden + 2 * hidden)


class SocRNN(nn.Module):
    """Прогноз на horizon шагов по последнему скрытому состоянию. Эталон задания Р5 занятия Т3.Б1.3.

    cell: rnn, gru или lstm. Вход (пакет, время, признаки), выход (пакет, horizon).
    """

    def __init__(self, cell="gru", n_in=6, hidden=32, horizon=10):
        super().__init__()
        layer = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = layer(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


def predict_values(model, X, batch=2048):
    """Выходы модели без softmax (для прогноза чисел): тензор X по частям, результат – массив NumPy."""
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)]).cpu().numpy()


# ======================================================================== неисправности датчика (Т3.Б1.4)
FAULTS = ["исправно", "залипание", "дрейф", "выброс", "шум"]


def load_faulty(path):
    """Поездки с датчиком движения: signal – исправная запись, faulty – запись с неисправностями (около 2 % времени),
    fault (N,) – вид неисправности каждого измерения (0 – исправно), label – маневр, trip – номер поездки.

    В файле испорченные измерения лежат отдельно, чтобы не хранить два почти одинаковых сигнала.
    """
    d = np.load(Path(path))
    signal = d["signal"].astype(np.float32)
    fault = d["fault"].astype(np.int64)
    faulty = signal.copy()
    faulty[fault > 0] = d["faulty_values"].astype(np.float32)
    return {"signal": signal, "faulty": faulty, "fault": fault,
            "label": d["label"].astype(np.int64), "trip": d["trip"].astype(np.int64)}


def window_faults(fault, trips, length=100, step=25, min_len=25):
    """Вид неисправности каждого окна (порядок окон как у make_windows).

    Окно считается неисправным, если испорчено не меньше min_len измерений (0,5 с); вид – самый частый в окне.
    """
    kinds = []
    bounds = np.r_[0, np.nonzero(np.diff(trips))[0] + 1, len(trips)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        for s in range(a, b - length + 1, step):
            bad = fault[s:s + length]
            bad = bad[bad > 0]
            kinds.append(int(np.bincount(bad).argmax()) if len(bad) >= min_len else 0)
    return np.array(kinds)


def pca_errors(pca, X):
    """Квадраты ошибок восстановления методом главных компонент, форма как у X. Эталон задания А1 занятия Т3.Б1.4."""
    flat = X.reshape(len(X), -1)
    return (pca.inverse_transform(pca.transform(flat)).reshape(X.shape) - X) ** 2


def channel_score(E, base):
    """Оценка необычности окна: ошибка каждого канала делится на его обычную ошибку base, берется худший канал.
    Эталон задания А1 занятия Т3.Б1.4. E – квадраты ошибок (окон, 6, измерений), base – 6 чисел."""
    return (E.mean(axis=2) / base).max(axis=1)


class DenseAE(nn.Module):
    """Автокодировщик на полносвязных слоях с узким горлом z чисел. Эталон задания А2 занятия Т3.Б1.4."""

    def __init__(self, z=8, hidden=128, channels=6, length=100):
        super().__init__()
        n = channels * length
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(n, hidden), nn.ReLU(), nn.Linear(hidden, z))
        self.decoder = nn.Sequential(nn.Linear(z, hidden), nn.ReLU(), nn.Linear(hidden, n), nn.Unflatten(1, (channels, length)))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class ConvAE(nn.Module):
    """Сверточный автокодировщик: горло – z каналов на 25 моментов времени. Эталон задания А5 занятия Т3.Б1.4."""

    def __init__(self, z=4, width=16, channels=6):
        super().__init__()
        w = width
        self.encoder = nn.Sequential(nn.Conv1d(channels, w, 5, stride=2, padding=2), nn.ReLU(),
                                     nn.Conv1d(w, 2 * w, 5, stride=2, padding=2), nn.ReLU(), nn.Conv1d(2 * w, z, 1))
        self.decoder = nn.Sequential(nn.ConvTranspose1d(z, 2 * w, 4, stride=2, padding=1), nn.ReLU(),
                                     nn.ConvTranspose1d(2 * w, w, 4, stride=2, padding=1), nn.ReLU(), nn.Conv1d(w, channels, 1))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def model_errors(model, X, batch=2048):
    """Квадраты ошибок восстановления автокодировщиком, форма как у X."""
    model.eval()
    with torch.no_grad():
        return np.concatenate([((model(x) - x) ** 2).numpy() for x in torch.from_numpy(X).split(batch)])


def choose_threshold(errors_val, q):
    """Порог: q-й процентиль оценок на исправной проверочной выборке. Эталон задания А3 занятия Т3.Б1.4."""
    return float(np.percentile(errors_val, q))


def false_alarms_per_hour(scores, kinds, threshold, step_seconds=0.5):
    """Ложных тревог на час исправной работы. Эталон задания А3 занятия Т3.Б1.4."""
    healthy = scores[kinds == 0]
    return float((healthy > threshold).sum() / (len(healthy) * step_seconds / 3600))


def recall_by_fault(scores, kinds, threshold):
    """Полнота по каждому виду неисправности: доля окон выше порога. Эталон задания А4 занятия Т3.Б1.4."""
    return {FAULTS[k]: float((scores[kinds == k] > threshold).mean()) for k in range(1, len(FAULTS))}


def stuck_windows(X, run=25):
    """Простое правило без модели: канал не меняется run измерений подряд. Эталон задания А4 занятия Т3.Б1.4."""
    same = np.diff(X, axis=2) == 0
    count = np.cumsum(np.pad(same, ((0, 0), (0, 0), (1, 0))), axis=2)
    return (count[:, :, run - 1:] - count[:, :, :-(run - 1)] == run - 1).any(axis=(1, 2))


def persistent_alarm(alarm, trips, k=4):
    """Тревога держится, только если сработали k окон подряд (это окно и k - 1 предыдущих) одной поездки.
    Эталон задания А6 занятия Т3.Б1.4."""
    out = np.zeros(len(alarm), dtype=bool)
    for t in np.unique(trips):
        a = np.concatenate([np.zeros(k - 1, dtype=bool), alarm[trips == t]])
        out[trips == t] = np.lib.stride_tricks.sliding_window_view(a, k).all(axis=1)
    return out


def episodes_found(alarm, kinds, trips):
    """Доля неисправностей (отрезков подряд идущих неисправных окон), на которых была хоть одна тревога, и их число."""
    start = np.r_[True, (np.diff(kinds) != 0) | (np.diff(trips) != 0)]
    number = np.cumsum(start) - 1
    bad = np.unique(number[kinds > 0])
    hit = np.unique(number[(kinds > 0) & alarm])
    return len(hit) / len(bad), len(bad)


# ======================================================================== сравнение архитектур (Т3.Б1.5)
def patches(x, size=5):
    """Окна (окон, 6, 100) в последовательность из 20 шагов: в каждом шаге 5 измерений по 6 каналам, форма (окон, 20, 30)."""
    return x.unfold(2, size, size).permute(0, 2, 1, 3).flatten(2)


class FeatureMLP(nn.Module):
    """Полносвязная сеть на 36 ручных признаках окна. Эталон задания В1 занятия Т3.Б1.5; при hidden=120 – 19 686 параметров."""

    def __init__(self, hidden=120):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(36, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 6))

    def forward(self, x):
        return self.net(x)


class ManeuverGRU(nn.Module):
    """GRU читает окно за 20 шагов, ответ по последней памяти. Эталон задания В1 занятия Т3.Б1.5; hidden=66 – 19 806 параметров."""

    def __init__(self, hidden=66):
        super().__init__()
        self.rnn = nn.GRU(30, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 6)

    def forward(self, x):
        states, _ = self.rnn(patches(x))
        return self.head(states[:, -1])


class ManeuverTransformer(nn.Module):
    """Два слоя nn.TransformerEncoderLayer над 20 шагами окна (Т3.Б1.5); при d=32, ff=72 – 19 958 параметров."""

    def __init__(self, d=32, ff=72):
        super().__init__()
        self.embed = nn.Linear(30, d)                              # шаг из 30 чисел в вектор длины d
        self.place = nn.Parameter(0.02 * torch.randn(1, 20, d))    # номер шага: само внимание порядка не видит
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=ff, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d, 6)

    def forward(self, x):
        return self.head(self.encoder(self.embed(patches(x)) + self.place).mean(dim=1))


def latency_ms(answer, one, repeats=200):
    """Время ответа на одно окно в миллисекундах: медиана repeats запусков после 20 прогревочных. Эталон задания В2 (Т3.Б1.5)."""
    times = []
    with torch.no_grad():
        for i in range(repeats + 20):
            start = time.perf_counter()
            answer(one)
            times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times[20:]))


def choose_model(table, weights, min_per_second=0, slowdown=10):
    """Выбор модели по весам критериев. Эталон задания В3 занятия Т3.Б1.5.

    table: имя -> (F-мера, время ответа в мс, число параметров); weights: веса качества, скорости и размера.
    Каждый критерий делится на лучший среди допустимых: F / лучшая F, лучшее время / время, меньший размер / размер.
    Модели, которые на бортовом компьютере (в slowdown раз медленнее) дают меньше min_per_second окон в секунду, выбывают.
    """
    fit_ones = {n: v for n, v in table.items() if 1000 / (v[1] * slowdown) >= min_per_second}
    if not fit_ones:
        return None, {}
    best_f = max(v[0] for v in fit_ones.values())
    best_ms = min(v[1] for v in fit_ones.values())
    best_size = min(v[2] for v in fit_ones.values())
    scores = {n: weights[0] * f / best_f + weights[1] * best_ms / ms + weights[2] * best_size / size
              for n, (f, ms, size) in fit_ones.items()}
    return max(scores, key=scores.get), scores


def load_phone_trips(folder):
    """Записи телефонов из папки: файлы <номер поездки>.npz с полями signal и labels. Эталон задания В4 занятия Т3.Б1.5.

    Возвращает (signal, labels, trips) подряд по всем поездкам; если меток нет, берет черновые draft_labels от prepare_phone.py.
    """
    signals, labels, trips = [], [], []
    for path in sorted(Path(folder).glob("*.npz")):
        d = np.load(path)
        lab = d["labels"] if "labels" in d.files else d["draft_labels"]
        signals.append(d["signal"].astype(np.float32))
        labels.append(lab.astype(np.int64))
        trips.append(np.full(len(lab), int(path.stem)))
    return np.concatenate(signals), np.concatenate(labels), np.concatenate(trips)


# ======================================================================== обратное распространение (Т3.Б2.1)
class Scalar:
    """Число, которое помнит, из чего получено. Эталон заданий Г2 и Г3 занятия Т3.Б2.1.

    parents – узлы, из которых получено число; local – местные производные по каждому из них.
    backward() обходит граф от этого узла ко входам и складывает градиенты в поле grad.
    """

    def __init__(self, data, parents=(), local=()):
        self.data, self.grad = float(data), 0.0
        self.parents, self.local = parents, local

    def __add__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)
        return Scalar(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)
        return Scalar(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, n):
        return Scalar(self.data ** n, (self,), (n * self.data ** (n - 1),))

    def tanh(self):
        t = math.tanh(self.data)
        return Scalar(t, (self,), (1 - t ** 2,))

    def relu(self):
        return Scalar(max(self.data, 0.0), (self,), (1.0 if self.data > 0 else 0.0,))

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __truediv__(self, other): return self * (other ** -1 if isinstance(other, Scalar) else 1 / other)
    __radd__, __rmul__ = __add__, __mul__
    def __rsub__(self, other): return (-self) + other
    def __repr__(self): return f"Scalar({self.data:.4f}, grad={self.grad:.4f})"

    def backward(self):
        order, seen = [], set()

        def visit(node):
            if id(node) not in seen:
                seen.add(id(node))
                for parent in node.parents:
                    visit(parent)
                order.append(node)

        visit(self)
        self.grad = 1.0
        for node in reversed(order):
            for parent, d in zip(node.parents, node.local):
                parent.grad += d * node.grad


def numeric_grad(f, x, eps=1e-5):
    """Градиент центральной разностью: (f(x + eps) − f(x − eps)) / (2·eps) по каждому числу. Эталон задания Г4 (Т3.Б2.1)."""
    x = np.array(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        up, down = x.copy(), x.copy()
        up.flat[i] += eps
        down.flat[i] -= eps
        grad.flat[i] = (f(up) - f(down)) / (2 * eps)
    return grad


def relative_error(p, q):
    """Длина разности двух градиентов, деленная на сумму их длин. Эталон задания Г4 занятия Т3.Б2.1."""
    p, q = np.ravel(p), np.ravel(q)
    return float(np.linalg.norm(p - q) / max(np.linalg.norm(p) + np.linalg.norm(q), 1e-12))


# ======================================================================== оптимизаторы и скорость обучения (Т3.Б2.2)
def sgd_step(w, g, state, lr):
    """Шаг против градиента. Эталон задания О1 занятия Т3.Б2.2; state – память метода между шагами."""
    return w - lr * g


def momentum_step(w, g, state, lr, beta=0.9):
    """Импульсный метод: v = beta·v + g, w = w − lr·v. Эталон задания О1 занятия Т3.Б2.2."""
    state["v"] = beta * state.get("v", 0) + g
    return w - lr * state["v"]


def adam_step(w, g, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """Adam с поправкой в начале обучения. Эталон задания О1 занятия Т3.Б2.2."""
    state["n"] = state.get("n", 0) + 1
    state["m"] = beta1 * state.get("m", 0) + (1 - beta1) * g
    state["s"] = beta2 * state.get("s", 0) + (1 - beta2) * g ** 2
    m = state["m"] / (1 - beta1 ** state["n"])
    s = state["s"] / (1 - beta2 ** state["n"])
    return w - lr * m / (np.sqrt(s) + eps)


def lr_range_test(make_model, make_opt, dataset, lr_min, lr_max, steps=200, batch=64, seed=1, loss_fn=F.cross_entropy):
    """Тест диапазона скорости обучения для любой сети. Эталон задания О3 занятия Т3.Б2.2.

    make_model() дает новую сеть, make_opt(параметры, lr) – оптимизатор. Скорость растет в одно и то же число раз за шаг.
    Возвращает скорости и сглаженные потери; останавливается, когда потери выросли в 4 раза от наименьших.
    """
    set_seed(seed)
    model = make_model()
    opt = make_opt(model.parameters(), lr_min)
    factor = (lr_max / lr_min) ** (1 / (steps - 1))
    rates, losses, smooth, lr = [], [], None, lr_min
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=True)
    batches = iter(loader)
    for _ in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr
        try:
            *inputs, target = next(batches)
        except StopIteration:                    # данных мало: начинаем следующую эпоху
            batches = iter(loader)
            *inputs, target = next(batches)
        loss = loss_fn(model(*inputs), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        smooth = loss.item() if smooth is None else 0.9 * smooth + 0.1 * loss.item()
        if not math.isfinite(smooth) or smooth > 4 * min(losses, default=smooth):
            break
        rates.append(lr)
        losses.append(smooth)
        lr *= factor
    return np.array(rates), np.array(losses)


def suggest_lr(rates, losses):
    """Скорость с наименьшими сглаженными потерями, деленная на 10. Эталон задания О3 занятия Т3.Б2.2."""
    return float(rates[np.argmin(losses)] / 10)


def warmup_cosine(step, total, warmup=0.1):
    """Доля от наибольшей скорости: разогрев по прямой, затем косинус до нуля. Эталон задания О5 занятия Т3.Б2.2."""
    n = warmup * total
    if step < n:
        return (step + 1) / n
    return 0.5 * (1 + math.cos(math.pi * (step - n) / (total - n)))


# ======================================================================== наблюдение за обучением (Т3.Б2.3)
class RunLogger:
    """Журнал опыта: файл <папка>/<имя>.csv по эпохам и строка в общей таблице journal.csv. Эталон задания Н1 (Т3.Б2.3).

    config – словарь настроек, data – версия данных. log(epoch=…, …) вызывают после каждой эпохи, finish(…) в конце опыта.
    """

    def __init__(self, name, config, folder="runs", data=""):
        self.name, self.config, self.data, self.rows = name, dict(config), data, []
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def log(self, **values):
        self.rows.append(values)

    def finish(self, **result):
        import pandas as pd
        if self.rows:
            pd.DataFrame(self.rows).to_csv(self.folder / f"{self.name}.csv", index=False)
        table = pd.DataFrame([{"name": self.name, **self.config, "data": self.data, **result}])
        path = self.folder / "journal.csv"
        if path.exists():
            old = pd.read_csv(path)
            table = pd.concat([old[old["name"] != self.name], table], ignore_index=True)
        table.to_csv(path, index=False)


def read_run(name, folder="runs"):
    """Журнал одного опыта по эпохам в виде DataFrame."""
    import pandas as pd
    return pd.read_csv(Path(folder) / f"{name}.csv")


def plot_runs(runs, metric, ax, folder="runs"):
    """Кривая metric нескольких опытов на одном рисунке. Эталон задания Н1 занятия Т3.Б2.3."""
    for name in runs:
        run = read_run(name, folder)
        ax.plot(run["epoch"], run[metric], marker="o", ms=3, label=name)
    ax.set_title(metric)
    ax.set_xlabel("эпоха")
    ax.legend(fontsize=8)


def check_initial_loss(model, xb, yb, n_classes=6, tolerance=0.3):
    """Потери необученной сети и True, если они близки к ln(число классов). Эталон задания Н2 занятия Т3.Б2.3."""
    with torch.no_grad():
        loss = F.cross_entropy(model(xb), yb).item()
    return loss, abs(loss - math.log(n_classes)) < tolerance


def overfit_one_batch(model, xb, yb, steps=150, target=0.05, lr=0.003):
    """Потери после steps шагов на одном пакете и True, если пакет выучен. Эталон задания Н2 занятия Т3.Б2.3."""
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item(), loss.item() < target


class EarlyStopping:
    """Ранняя остановка: step(потери на проверке, модель) вернет True, если patience эпох нет улучшения.

    Лучшие веса лежат в best_weights. Эталон задания Н5 занятия Т3.Б2.3.
    """

    def __init__(self, patience=4):
        self.patience, self.best, self.bad, self.best_weights = patience, float("inf"), 0, None

    def step(self, val_loss, model):
        if val_loss < self.best:
            self.best, self.bad = val_loss, 0
            self.best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            self.bad += 1
        return self.bad >= self.patience


# ======================================================================== подбор гиперпараметров (Т3.Б2.4)
def log_uniform(rng, low, high):
    """Случайное число по логарифмической шкале: все порядки от low до high равновероятны. Эталон задания П1 (Т3.Б2.4)."""
    return 10 ** rng.uniform(math.log10(low), math.log10(high))


def sample_config(rng):
    """Случайные настройки из пространства поиска занятия. Эталон задания П1 занятия Т3.Б2.4."""
    return {
        "lr": log_uniform(rng, 1e-4, 1e-1),
        "width": int(rng.choice([8, 12, 16, 24, 32])),
        "dropout": float(rng.uniform(0, 0.5)),
        "weight_decay": log_uniform(rng, 1e-5, 1),
        "batch": int(rng.choice([32, 64, 128])),
    }


def hp_importance(table):
    """Важность настроек по случайному лесу. Эталон задания П4 занятия Т3.Б2.4.

    table – таблица опытов со столбцами lr, width, dropout, weight_decay, batch и оценкой score.
    """
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    features = pd.DataFrame({
        "скорость обучения": np.log10(table["lr"]), "ширина": table["width"], "прореживание": table["dropout"],
        "снижение весов": np.log10(table["weight_decay"]), "пакет": table["batch"],
    })
    forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0)
    forest.fit(features, table["score"])
    return pd.Series(forest.feature_importances_, index=features.columns).sort_values(ascending=False)


# ======================================================================== интерпретация результатов (Т3.Б2.5)
def bootstrap_ci(metric, y, p, n=1000, groups=None, seed=0):
    """Доверительный интервал 95 % метрики бутстрепом. Эталон задания М1 занятия Т3.Б2.5.

    metric(y, p) – число. groups=None: выбираются отдельные примеры; иначе целые группы (номер поездки, дня, человека
    для каждого примера) – так нужно, когда примеры внутри группы похожи друг на друга.
    """
    rng = np.random.default_rng(seed)
    rows = None if groups is None else [np.nonzero(groups == g)[0] for g in np.unique(groups)]
    values = []
    for _ in range(n):
        if rows is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        values.append(metric(y[idx], p[idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def paired_diff_ci(metric, y, p_old, p_new, n=1000, groups=None, seed=0):
    """Интервал 95 % для разности «новая минус старая» на одних и тех же выборках. Эталон задания М1 (Т3.Б2.5)."""
    both = np.stack([p_old, p_new], axis=1)
    return bootstrap_ci(lambda y_, q: metric(y_, q[:, 1]) - metric(y_, q[:, 0]), y, both, n, groups, seed)


def reliability_table(confidence, correct, bins=10):
    """Уверенность и доля верных ответов по корзинам. Эталон задания М2 занятия Т3.Б2.5."""
    import pandas as pd
    number = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = []
    for k in range(bins):
        inside = number == k
        if inside.any():
            rows.append({"корзина": f"{k / bins:.1f}–{(k + 1) / bins:.1f}", "ответов": int(inside.sum()),
                         "уверенность": confidence[inside].mean(), "доля верных": correct[inside].mean()})
    return pd.DataFrame(rows)


def ece(table):
    """Ожидаемая ошибка калибровки по таблице reliability_table. Эталон задания М2 занятия Т3.Б2.5."""
    gap = (table["уверенность"] - table["доля верных"]).abs()
    return float((gap * table["ответов"]).sum() / table["ответов"].sum())


def best_temperature(z_val, y_val):
    """Температура с наименьшей перекрестной энтропией на проверочной части. Эталон задания М2 занятия Т3.Б2.5."""
    grid = np.arange(0.5, 5.01, 0.05)
    z, target = torch.as_tensor(z_val), torch.as_tensor(y_val)
    return float(grid[np.argmin([F.cross_entropy(z / T, target).item() for T in grid])])
