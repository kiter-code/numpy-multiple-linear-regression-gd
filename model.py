"""
NumPy Multiple Linear Regression GD

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - shuffle_xy
import numpy as np


def shuffle_xy(X, y, seed=42):

    # 1. Определяем количество объектов
    n = X.shape[0]

    # 2. Создаём генератор случайных чисел
    # с использованием seed
    rng = np.random.default_rng(seed)

    # 3. Создаём случайную перестановку индексов
    indices = rng.permutation(n)

    # 4. Перемешиваем строки матрицы признаков
    X_shuffled = X[indices]

    # 5. Перемешиваем целевые значения
    # используя те же индексы
    y_shuffled = y[indices]

    # 6. Возвращаем результат
    return X_shuffled, y_shuffled

# Step 2 - split_train_val_test
def split_train_val_test(X, y, train_frac=0.6, val_frac=0.2):

    # 1. Определяем общее количество объектов
    n = X.shape[0]

    # 2. Вычисляем размер обучающей выборки
    n_train = int(n * train_frac)

    # 3. Вычисляем размер валидационной выборки
    n_val = int(n * val_frac)

    # 4. Определяем индекс окончания валидационной выборки
    val_end = n_train + n_val

    # 5. Формируем обучающую выборку
    X_train = X[:n_train]
    y_train = y[:n_train]

    # 6. Формируем валидационную выборку
    X_val = X[n_train:val_end]
    y_val = y[n_train:val_end]

    # 7. Формируем тестовую выборку
    X_test = X[val_end:]
    y_test = y[val_end:]

    # 8. Возвращаем результаты
    return X_train, y_train, X_val, y_val, X_test, y_test

# Step 3 - compute_feature_stats
import numpy as np


def compute_feature_stats(X):

    # 1. Вычисляем среднее каждого признака
    mean = np.mean(X, axis=0)

    # 2. Вычисляем стандартное отклонение каждого признака
    std = np.std(X, axis=0)

    # 3. Находим элементы std, равные нулю,
    # и заменяем их на единицу
    std[std == 0] = 1

    # 4. Возвращаем два массива
    return mean, std

# Step 4 - standardize_features
import numpy as np


def standardize_features(X, mean, std):

    # 1. Центрируем признаки
    X_centered = X - mean

    # 2. Масштабируем признаки
    X_scaled = X_centered / std

    # 3. Возвращаем результат
    return X_scaled

# Step 5 - add_bias_column
import numpy as np


def add_bias_column(X):

    # 1. Определяем количество строк
    n = X.shape[0]

    # 2. Создаём столбец единиц размерности (n, 1)
    ones = np.ones((n, 1))

    # 3. Объединяем столбец единиц и исходную матрицу
    X_new = np.concatenate((ones, X), axis=1)

    # 4. Возвращаем результат
    return X_new

# Step 6 - prepare_design_matrix
def prepare_design_matrix(X, mean, std):

    # 1. Вызываем ранее написанную функцию
    # для стандартизации признаков
    X_scaled = standardize_features(X, mean, std)

    # 2. Вызываем ранее написанную функцию
    # для добавления столбца единиц
    X_design = add_bias_column(X_scaled)

    # 3. Возвращаем готовую матрицу
    return X_design

# Step 7 - predict_linear
import numpy as np


def predict_linear(X, weights):

    # 1. Выполняем матричное умножение
    # матрицы признаков на вектор весов
    y_pred = X @ weights
    # 2. Возвращаем предсказания
    return y_pred

# Step 8 - mse_loss
import numpy as np


def mse_loss(y_true, y_pred):

    # 1. Вычисляем разницу между истинными
    # и предсказанными значениями
    residuals = y_true - y_pred

    # 2. Возводим каждую ошибку в квадрат
    squared_errors = residuals ** 2

    # 3. Вычисляем среднее квадратов ошибок
    mse = np.mean(squared_errors)

    # 4. Возвращаем результат в виде float
    return float(mse)

# Step 9 - mse_gradient
import numpy as np


def mse_gradient(X, y_true, y_pred):

    # 1. Определяем количество объектов
    n = X.shape[0]

    # 2. Вычисляем ошибки предсказаний
    residuals = y_pred - y_true

    # 3. Транспонируем матрицу признаков
    X_transposed = X.T

    # 4. Выполняем матричное умножение
    product = X_transposed @ residuals

    # 5. Умножаем результат на коэффициент 2/n
    gradient = product * (2/n)

    # 6. Возвращаем вектор градиентов
    return gradient

# Step 10 - normal_equation
import numpy as np


def normal_equation(X, y):

    # 1. Транспонируем матрицу признаков
    X_transposed = X.T

    # 2. Вычисляем матрицу A
    A = X_transposed @ X

    # 3. Вычисляем вектор b
    b = X_transposed @ y

    # 4. Решаем систему уравнений
    try:
        weights = np.linalg.solve(A, b)

    except np.linalg.LinAlgError:
        weights = np.linalg.pinv(X) @ y

    # 5. Возвращаем оптимальные веса
    return weights

# Step 11 - initialize_weights
import numpy as np


def initialize_weights(n_features, seed=None):

    # 1. Проверяем, передал ли пользователь seed
    if seed is not None:
        np.random.seed(seed)

    # 2. Генерируем случайные веса
    # Среднее = 0
    # Стандартное отклонение = 0.01
    # Количество весов = n_features
    weights = np.random.normal(loc=0, scale=0.01, size=n_features)

    # 3. Возвращаем массив весов
    return weights

# Step 12 - gd_step
import numpy as np


def gd_step(X, y, weights, lr):

    # 1. Получаем предсказания модели
    # Используем predict_linear()
    y_pred = predict_linear(X, weights)

    # 2. Вычисляем градиент MSE
    # Используем mse_gradient()
    gradient = mse_gradient(X, y, y_pred)

    # 3. Обновляем веса по формуле
    new_weights = weights - (lr * gradient)

    # 4. Возвращаем обновлённые веса
    return new_weights

# Step 13 - epoch_train_val_losses
def epoch_train_val_losses(X_train, y_train, X_val, y_val, weights):

    # 1. Получаем предсказания на обучающей выборке
    y_train_pred = predict_linear(X_train, weights)

    # 2. Вычисляем ошибку на обучающей выборке
    train_loss = mse_loss(y_train, y_train_pred)

    # 3. Получаем предсказания на валидационной выборке
    y_val_pred = predict_linear(X_val, weights)

    # 4. Вычисляем ошибку на валидационной выборке
    val_loss = mse_loss(y_val, y_val_pred)

    # 5. Возвращаем обе ошибки
    return train_loss, val_loss

# Step 14 - update_early_stop_state
def update_early_stop_state(
    val_loss, best_val_loss, wait,
    weights, best_weights, patience
):

    # 1. Проверяем, улучшилась ли модель
    if val_loss < best_val_loss:

        # Обновляем лучшую ошибку
        best_val_loss = val_loss

        # Сохраняем копию лучших весов
        best_weights = weights.copy()

        # Сбрасываем счётчик ожидания
        wait = 0

        # Продолжаем обучение
        stop = False

    # 2. Если модель не улучшилась
    else:

        # Увеличиваем счётчик ожидания
        wait += 1

        # Проверяем необходимость остановки
        stop = wait >= patience

    # 3. Возвращаем обновлённое состояние
    return best_val_loss, wait, best_weights, stop

# Step 15 - init_training_state
import numpy as np


def init_training_state(n_features, seed=None):

    # 1. Инициализируем веса с помощью
    # ранее написанной функции
    weights = initialize_weights(n_features, seed=seed)

    # 2. Создаём словарь состояния обучения
    state = {
        "weights": weights,
        "best_weights": weights.copy(),
        "best_val_loss": np.inf,
        "wait": 0,
        "train_losses": [],
        "val_losses": [],
        "stopped": False
    }

    # 3. Возвращаем словарь
    return state

# Step 16 - run_one_epoch
def run_one_epoch(
    state, X_train, y_train,
    X_val, y_val, lr, patience
):

    # 1. Обновляем текущие веса модели
    state["weights"] = gd_step(
        X_train,
        y_train,
        state["weights"],
        lr
    )

    # 2. Вычисляем ошибки на двух выборках
    train_loss, val_loss = epoch_train_val_losses(
        X_train,
        y_train,
        X_val,
        y_val,
        state["weights"]
    )

    # 3. Добавляем ошибки в историю обучения
    state["train_losses"].append(train_loss)
    state["val_losses"].append(val_loss)

    # 4. Обновляем состояние Early Stopping
    best_val_loss, wait, best_weights, stop = update_early_stop_state(
        val_loss,
        state["best_val_loss"],
        state["wait"],
        state["weights"],
        state["best_weights"],
        patience
    )

    # 5. Записываем обновлённые значения в словарь
    state["best_val_loss"] = best_val_loss
    state["wait"] = wait
    state["best_weights"] = best_weights
    state["stopped"] = stop

    # 6. Возвращаем обновлённое состояние
    return state

# Step 17 - train_batch_gd
def train_batch_gd(
    X_train, y_train, X_val, y_val,
    lr, epochs, patience, seed=None
):

    # 1. Определяем количество весов
    n_features = X_train.shape[1]

    # 2. Инициализируем состояние обучения
    state = init_training_state(
        n_features,
        seed=seed
    )

    # 3. Запускаем цикл обучения
    for epoch in range(epochs):

        # 4. Выполняем одну эпоху
        state = run_one_epoch(
            state, X_train, y_train,
            X_val, y_val, lr, patience)

        # 5. Проверяем необходимость ранней остановки
        if state["stopped"]:
            break

    # 6. Возвращаем лучшие веса и историю ошибок
    return state["best_weights"], state["train_losses"], state["val_losses"]

# Step 18 - mean_absolute_error
import numpy as np


def mean_absolute_error(y_true, y_pred):

    # 1. Вычисляем разницу между истинными
    # и предсказанными значениями
    residuals = y_true - y_pred

    # 2. Берём абсолютное значение каждой ошибки
    absolute_errors = abs(residuals)

    # 3. Вычисляем среднее абсолютных ошибок
    mae = np.mean(absolute_errors)

    # 4. Возвращаем результат
    return float(mae)

# Step 19 - root_mean_squared_error
import numpy as np


def root_mean_squared_error(y_true, y_pred):

    # 1. Вычисляем ошибки предсказаний
    residuals = y_true - y_pred


    # 2. Возводим ошибки в квадрат
    squared_errors = residuals ** 2

    # 3. Вычисляем среднее квадратов ошибок
    mse = np.mean(squared_errors)

    # 4. Извлекаем квадратный корень
    rmse = np.sqrt(mse)

    # 5. Возвращаем результат
    return float(rmse)

# Step 20 - r_squared
import numpy as np


def r_squared(y_true, y_pred):

    # 1. Вычисляем среднее истинных значений
    y_mean = np.mean(y_true)

    # 2. Вычисляем ошибки предсказаний
    residuals = y_true - y_pred

    # 3. Вычисляем сумму квадратов остатков
    ss_res = np.sum(residuals ** 2)

    # 4. Вычисляем отклонения истинных значений
    # от их среднего
    deviations = y_true - y_mean

    # 5. Вычисляем общую сумму квадратов
    ss_tot = np.sum(deviations ** 2)

    if ss_tot == 0:
        return float("nan")

    # 6. Вычисляем коэффициент детерминации
    r2 = 1 - ss_res / ss_tot

    # 7. Возвращаем результат
    return float(r2)

# Step 21 - evaluate_regression
def evaluate_regression(y_true, y_pred):

    # 1. Вычисляем MAE
    mae = mean_absolute_error(y_true, y_pred)

    # 2. Вычисляем RMSE
    rmse = root_mean_squared_error(y_true, y_pred)

    # 3. Вычисляем коэффициент детерминации
    r2 = r_squared(y_true, y_pred)

    # 4. Формируем словарь с метриками
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }

    # 5. Возвращаем словарь
    return metrics

# Step 22 - learning_curve_data
def learning_curve_data(train_losses, val_losses):

    # 1. Определяем количество пройденных эпох
    n = len(train_losses)

    # 2. Создаём список номеров эпох
    epochs = list(range(1, n + 1))

    # 3. Преобразуем ошибки обучения в список
    train = [float(x) for x in train_losses]

    # 4. Преобразуем ошибки валидации в список
    val = [float(x) for x in val_losses]

    # 5. Возвращаем три списка
    return epochs, train, val

# Step 23 - weights_l2_distance
import numpy as np


def weights_l2_distance(w_gd, w_closed):

    # 1. Вычисляем разницу между весами
    diff = w_gd - w_closed

    # 2. Возводим разницу в квадрат
    squared_diff = diff ** 2

    # 3. Вычисляем сумму квадратов
    sum_squared = np.sum(squared_diff)

    # 4. Извлекаем квадратный корень
    distance = np.sqrt(sum_squared)

    # 5. Возвращаем результат
    return float(distance)

# Step 24 - create_lr_model
def create_lr_model(learning_rate=0.01, epochs=1000,
                    patience=50, seed=0):

    model = {
        # 1. Гиперпараметры
        "learning_rate": learning_rate,
        "epochs": epochs,
        "patience": patience,
        "seed": seed,

        # 2. Параметры необученной модели
        "weights": None,
        "normal_weights": None,
        "mean": None,
        "std": None,

        # 3. История ошибок
        "train_losses": [],
        "val_losses": []
    }

    # 4. Возвращаем словарь
    return model

# Step 25 - fit_lr_model
def fit_lr_model(model, X_train, y_train, X_val, y_val):

    # 1. Вычисляем статистики обучающей выборки
    mean, std = compute_feature_stats(X_train)

    # 2. Подготавливаем матрицы признаков
    X_train_design = prepare_design_matrix(X_train, mean, std)
    X_val_design = prepare_design_matrix(X_val, mean, std)

    # 3. Получаем гиперпараметры из словаря
    lr = model['learning_rate']
    epochs = model['epochs']
    patience = model['patience']
    seed = model['seed']

    # 4. Обучаем модель градиентным спуском
    weights, train_losses, val_losses = train_batch_gd(
    X_train_design,
    y_train,
    X_val_design,
    y_val,
    lr,
    epochs,
    patience,
    seed=seed
    )

    # 5. Вычисляем веса нормальным уравнением
    normal_weights = normal_equation(X_train_design, y_train)

    # 6. Обновляем словарь модели
    model["mean"] = mean
    model["std"] = std
    model["weights"] = weights
    model["normal_weights"] = normal_weights
    model["train_losses"] = train_losses
    model["val_losses"] = val_losses

    # 7. Возвращаем обученную модель
    return model

# Step 26 - predict_lr_model
def predict_lr_model(model, X):

    # 1. Извлекаем параметры обученной модели
    mean = model["mean"]
    std = model["std"]
    weights = model["weights"]

    # 2. Подготавливаем матрицу признаков
    X_design = prepare_design_matrix(X, mean, std)

    # 3. Получаем предсказания
    y_pred = predict_linear(X_design, weights)

    # 4. Возвращаем предсказания
    return y_pred

# Step 27 - score_lr_model
def score_lr_model(model, X, y):

    # 1. Получаем предсказания обученной модели
    y_pred = predict_lr_model(model, X)

    # 2. Вычисляем метрики качества
    metrics = evaluate_regression(y, y_pred)

    # 3. Возвращаем словарь с метриками
    return metrics

# Step 28 - compare_with_normal_equation
def compare_with_normal_equation(model):

    # 1. Извлекаем веса градиентного спуска
    weights = model['weights']

    # 2. Извлекаем веса нормального уравнения
    normal_weights = model['normal_weights']

    # 3. Вычисляем L2-расстояние
    distance = weights_l2_distance(weights, normal_weights)

    # 4. Возвращаем результат в формате float
    return float(distance)

