# Монокулярная Visual SLAM Система

## Документация проекта — версия 0.1.0

> Реализация системы одновременной локализации и картографирования (SLAM) для монокулярной камеры FPV-дрона при полётах внутри помещений. Написана на Python, оптимизирована для работы на CPU.

---

## 1. Обзор системы

### 1.1 Назначение

Система принимает видеопоток от монокулярной камеры (FPV-дрон, веб-камера, файл) и в реальном времени:

- оценивает 6-DoF позу камеры в пространстве;
- строит разреженную 3D-карту окружения;
- визуализирует траекторию, карту и воксельную модель в 3D.

### 1.2 Целевая платформа

- **Язык:** Python 3.10+
- **Процессор:** CPU (оптимизация для одного ядра)
- **GPU:** не требуется (опционально поддерживается LightGlue/PyTorch)
- **ОС:** Windows / Linux

### 1.3 Ключевые характеристики

| Параметр | Значение |
|---|---|
| Обработка видео 640×480 | ~30 FPS на CPU |
| Success rate (тестовое видео) | 99,9 % |
| Ключевых кадров (707 кадров) | 15 |
| Точек карты | ~8 500 |
| Метод признаков | ORB (бинарные дескрипторы) |
| Оценка позы | Essential Matrix + RANSAC |
| Триангуляция | DLT (Direct Linear Transform) |

---

## 2. Архитектура

```
┌─────────────────────────────────────────────────────┐
│                     main.py                         │
│   ┌───────────┐   CLI   ┌───────────────────────┐   │
│   │  argparse  │────────▶│     run_cli()         │   │
│   └───────────┘         └───────────────────────┘   │
│   ┌───────────┐   GUI   ┌───────────────────────┐   │
│   │  PyQt6     │────────▶│  MainWindow + Worker   │   │
│   └───────────┘         └───────────────────────┘   │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│                    config.py                         │
│   SLAMConfig (dataclass) — единый центр настроек     │
│   Загрузка из YAML, валидация, сохранение             │
└─────────────────────────────────────────────────────┘

┌──────────────────┐  ┌──────────────────────────────┐
│  data_io/         │  │  core/                       │
│  ┌──────────────┐ │  │  ┌────────────────────────┐  │
│  │ VideoSource  │─┼──▶│  │    SLAMTracker         │  │
│  │  (abstract)  │ │  │  │  (координатор)          │  │
│  ├──────────────┤ │  │  └────────┬───────────────┘  │
│  │ VideoFile    │ │  │           │                  │
│  │ Dataset      │ │  │  ┌────────▼───────────────┐  │
│  │ Camera       │ │  │  │ FeatureExtractor (ORB) │  │
│  └──────────────┘ │  │  │ detect + match         │  │
└──────────────────┘  │  └────────┬───────────────┘  │
                      │           │                  │
                      │  ┌────────▼───────────────┐  │
                      │  │  VisualOdometry        │  │
                      │  │  essential matrix      │  │
                      │  │  PnP + RANSAC          │  │
                      │  │  triangulation (DLT)   │  │
                      │  └────────┬───────────────┘  │
                      │           │                  │
                      │  ┌────────▼───────────────┐  │
                      │  │   MapManager           │  │
                      │  │   keyframes (sliding   │  │
                      │  │   window)              │  │
                      │  │   3D points (bounded)  │  │
                      │  │   occupancy grid       │  │
                      │  └────────────────────────┘  │
                      └──────────────────────────────┘

┌──────────────────┐  ┌──────────────────────────────┐
│  slam_logging/    │  │  gui/                        │
│  RuntimeLogger    │  │  MainWindow (PyQt6)          │
│  SLAMLogger       │  │  Visualization3D (pyqtgraph)  │
│  (in-memory)      │  │  SettingsDialog              │
└──────────────────┘  └──────────────────────────────┘

┌──────────────────┐  ┌──────────────────────────────┐
│  utils/           │  │  evaluation/                 │
│  geometry.py      │  │  metrics.py (ATE, RPE)       │
│  math_utils.py    │  │  baselines.py                │
│  (SVD, SE(3),     │  │  evaluation.py               │
│   quaternion)     │  └──────────────────────────────┘
└──────────────────┘
```

### 2.1 Компоненты

| Модуль | Файл | Назначение |
|---|---|---|
| **SLAMTracker** | `core/tracker.py` | Главный координатор. State-машина: IDLE → INIT → TRACKING → LOST → RELOCALIZED |
| **FeatureExtractor** | `core/features.py` | Детектирование и описание ключевых точек. ORB (по умолчанию, CPU) |
| **VisualOdometry** | `core/vo.py` | Оценка позы: Essential Matrix, PnP+RANSAC, триангуляция DLT |
| **MapManager** | `core/mapping.py` | Управление ключевыми кадрами (sliding window), 3D точками, occupancy grid |
| **CameraModel** | `core/camera.py` | Модель камеры: интринсики, дисторсия (DSO polynomial / OpenCV fisheye), фотокалибровка |
| **VideoSource** | `data_io/video_source.py` | Абстракция источника: файл, датасет TUM, веб-камера |
| **Visualization3D** | `gui/visualization3d.py` | 3D-визуализация: траектория, карта, воксели, фрустумы (pyqtgraph.opengl) |
| **SLAMWorker** | `gui/main_window.py` | Фоновый поток обработки кадров, thread-safe сигналы в GUI |

### 2.2 Поток данных

```
Кадр (640×480, grayscale)
    │
    ▼
ORB detectAndCompute → keypoints (N×2), descriptors (N×32)
    │
    ▼
BFMatcher (Hamming, cross-check) → matches (idx1, idx2, confidence)
    │
    ▼
┌─── Frame 0 ──────────────────────────────────┐
│   Set identity pose, add first keyframe       │
└────────────────────────────────────────────────┘
    │
    ▼
┌─── Frame 1 ──────────────────────────────────┐
│   Essential Matrix (RANSAC) → R, t           │
│   recoverPose → pose T_rel                   │
│   Compose: T_world = T_rel @ T_prev          │
│   Triangulate → 3D points                    │
│   Add keyframe                                │
└────────────────────────────────────────────────┘
    │
    ▼
┌─── Frame 2+ ─────────────────────────────────┐
│   Match current vs. previous frame            │
│   Essential Matrix → relative pose            │
│   T_world = T_rel @ T_prev                    │
│   (optional) PnP refinement against map      │
│   Triangulate new 3D points                   │
│   Keyframe selection (distance + gap)         │
│   Relocalization if tracking lost             │
└────────────────────────────────────────────────┘
```

---

## 3. Математические методы

### 3.1 Модель камеры

**Pinhole модель** с матрицей внутренних параметров:

$$
K = \begin{pmatrix}
f_x & 0 & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{pmatrix}
$$

где $f_x = f_x^{\text{norm}} \cdot W$, $f_y = f_y^{\text{norm}} \cdot H$, $c_x = c_x^{\text{norm}} \cdot W$, $c_y = c_y^{\text{norm}} \cdot H$.

**Проекция 3D → 2D:**

$$
\begin{pmatrix} u \\ v \\ 1 \end{pmatrix} \sim K \begin{pmatrix} X/Z \\ Y/Z \\ 1 \end{pmatrix}
= \begin{pmatrix} f_x \cdot X/Z + c_x \\ f_y \cdot Y/Z + c_y \\ 1 \end{pmatrix}
$$

**Обратная проекция (2D → луч):**

$$
\mathbf{d} = \begin{pmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{pmatrix},
\quad \hat{\mathbf{d}} = \frac{\mathbf{d}}{\|\mathbf{d}\|}
$$

### 3.2 ORB Features

**FAST** детектор: точка считается ключевой, если $N$ из 16 пикселей в круге радиуса 3 отличаются от центра на порог $t$.

**BRIEF** дескриптор: 256-битный векиктор из сравнений интенсивностей случайных пар пикселей.

**Сопоставление:** расстояние Хэмминга с cross-check:

$$
\text{match}(d_1, d_2) \iff d_1 = \text{NN}(d_2) \land d_2 = \text{NN}(d_1)
$$

где $\text{NN}(d)$ — ближайший сосед по Хэммингу.

### 3.3 Essential Matrix

Связывает нормализованные координаты соответствующих точек:

$$
\mathbf{x}_2^\top E \mathbf{x}_1 = 0, \quad E = [t]_\times R
$$

где $[t]_\times$ — кососимметричная матрица:

$$
[t]_\times = \begin{pmatrix}
0 & -t_z & t_y \\
t_z & 0 & -t_x \\
-t_y & t_x & 0
\end{pmatrix}
$$

**RANSAC** для устойчивости к выбросам:

$$
P_{\text{success}} = 1 - (1 - w^n)^N
$$

где $w$ — доля inliers, $n = 5$ (минимальный набор), $N$ — число итераций.

При $w = 0.5$, $P = 0.999$: $N = \lceil \log(0.001) / \log(1 - 0.5^5) \rceil \approx 117$.

**Разложение E:** `cv2.recoverPose` даёт до 4 решений $(R, t)$, выбирается по **cheirality constraint**:

$$
Z_1 = (R_1 \mathbf{X} + t_1)_z > 0 \quad \land \quad Z_2 = (R_2 \mathbf{X} + t_2)_z > 0
$$

### 3.4 Композиция поз

Позы хранятся как **world-to-camera** SE(3)-матрицы:

$$
T = \begin{pmatrix} R & t \\ 0 & 1 \end{pmatrix}, \quad X_{\text{cam}} = R X_{\text{world}} + t
$$

При трекинге `cv2.recoverPose` возвращает $R_{\text{rel}}, t_{\text{rel}}$, связывающие предыдущий и текущий кадры:

$$
X_{\text{cam, curr}} = R_{\text{rel}} X_{\text{cam, prev}} + t_{\text{rel}}
$$

Композиция для получения позы в мировых координатах:

$$
T_{\text{world→curr}} = T_{\text{rel}} \cdot T_{\text{world→prev}}
$$

**Позиция камеры в мировых координатах** (для визуализации траектории):

$$
X_{\text{cam, world}} = -R^\top t
$$

### 3.5 PnP (Perspective-n-Point)

Минимизация ошибки репроекции:

$$
\min_{R, t} \sum_i \left\| \mathbf{x}_i - \pi(R \mathbf{X}_i + t) \right\|^2
$$

где $\pi(X, Y, Z) = (f_x X/Z + c_x,\; f_y Y/Z + c_y)$.

Используется **EPnP** (Fischler–Bolles) с RANSAC — closed-form решение через 4 контрольные точки.

### 3.6 Триангуляция (DLT)

Проекционные матрицы: $P_1 = K[I|0]$, $P_2 = K[R|t]$.

Из условия $\mathbf{x} \times (P\mathbf{X}) = 0$:

$$
\begin{pmatrix}
0 & -\mathbf{x}_1^\top P_1^{(3)} + P_1^{(2)} \\
\mathbf{x}_1^\top P_1^{(3)} - P_1^{(1)} & 0 \\
0 & -\mathbf{x}_2^\top P_2^{(3)} + P_2^{(2)} \\
\mathbf{x}_2^\top P_2^{(3)} - P_2^{(1)} & 0
\end{pmatrix} \mathbf{X}_{\text{homog}} = 0
$$

Решение — правый сингулярный вектор SVD, соответствующий наименьшему сингулярному числу.

**Cheirality check** после триангуляции:

$$
(T_1 \mathbf{X}_{\text{homog}})_z > 0 \quad \land \quad (T_2 \mathbf{X}_{\text{homog}})_z > 0
$$

### 3.7 Отбор ключевых кадров

Кадр становится ключевым, если выполняется **хотя бы одно** условие:

1. **Нет ключевых кадров** — первый кадр
2. **Временной интервал:** $N_{\text{since\_last}} \geq \text{max\_frames\_gap}$ (по умолч. 25)
3. **Минимальный зазор:** $N_{\text{since\_last}} \geq 5$ И перевод $\|\mathbf{t}_{\text{curr}} - \mathbf{t}_{\text{last}}\| \geq d_{\min}$ (0.08)
4. **Изменение сцены:** $|1 - N_{\text{kp, curr}} / N_{\text{kp, last}}| > 0.4$

### 3.8 Occupancy Grid

3D воксельная сетка для визуализации плотности:

- Размер ячейки: $0.5$ м
- Максимум ячеек: 50 000
- При превышении — prune наименее плотных (до 50 %)

Цвет ячейки по плотности:

| Плотность | Цвет | Значение |
|---|---|---|
| 3–5 pts | Зелёный | Свободное пространство |
| 6–14 pts | Жёлтый | Потенциальное препятствие |
| 15–29 pts | Оранжевый | Вероятное препятствие |
| 30+ pts | Красный | Препятствие |

### 3.9 Метрики оценки (Evaluation)

**Umeyama (Similarity Transform)** — выравнивание оцениваемой траектории с ground truth:

$$
\min_{R, s, \mathbf{t}} \sum_i \| \mathbf{y}_i - (s R \mathbf{x}_i + \mathbf{t}) \|^2
$$

Решение через SVD ковариационной матрицы $\Sigma = \frac{1}{n}(X - \bar{\mathbf{x}})^\top(Y - \bar{\mathbf{y}})$:

$$
R = V^\top U^\top \text{ (с коррекцией отражения)}, \quad
s = \frac{\sum (Y - \bar{\mathbf{y}}) \cdot (R(X - \bar{\mathbf{x}}))}{\sum \|X - \bar{\mathbf{x}}\|^2}, \quad
\mathbf{t} = \bar{\mathbf{y}} - s R \bar{\mathbf{x}}
$$

**ATE (Absolute Trajectory Error):**

$$
\text{ATE}_{\text{RMSE}} = \sqrt{\frac{1}{N} \sum_{i=1}^N \| \mathbf{t}_i^{\text{gt}} - \mathbf{t}_i^{\text{est}} \|^2}
$$

**RPE (Relative Pose Error)** для интервала $\Delta$:

$$
T_{\text{rel}}^{(i)} = T_i^{-1} T_{i+\Delta}
$$

$$
\text{RPE}_{\text{trans}} = \frac{1}{N-\Delta} \sum_i \| t_{\text{rel}, i}^{\text{gt}} - t_{\text{rel}, i}^{\text{est}} \|
$$

$$
\text{RPE}_{\text{rot}} = \frac{1}{N-\Delta} \sum_i \arccos\left(\frac{\operatorname{tr}(R_{\text{rel}, i}^{\text{gt}\top} R_{\text{rel}, i}^{\text{est}}) - 1}{2}\right)
$$

---

## 4. Результаты тестирования

### 4.1 Тестовое видео

| Параметр | Значение |
|---|---|
| Файл | `test_video.mp4` |
| Разрешение (исходное) | 1280 × 720 |
| Разрешение (обработка) | 640 × 480 |
| Количество кадров | 707 |
| Частота кадров | 24.1 FPS |

### 4.2 Результаты SLAM (CLI, полный прогон)

| Метрика | Значение |
|---|---|
| **Tracking success rate** | **99.9 %** |
| **Обработано кадров** | 707 |
| **Ключевых кадров** | 15 |
| **Точек карты** | 8 474 |
| **Inliers (типичный кадр)** | 180–330 |
| **Средняя скорость** | ~30 FPS |
| **Время полного прогона** | 22.1 с |

### 4.3 Интеграционные тесты

```
tests/test_integration.py — 7/7 PASSED
  ✓ test_tracker_processes_all_frames    (23.2 с)
  ✓ test_trajectory_grows
  ✓ test_map_points_created
  ✓ test_keyframes_selected
  ✓ test_summary_is_valid
  ✓ test_initialization_from_video
  ✓ test_orb_detect_and_match
```

### 4.4 Unit-тесты

```
143 / 169 PASSED
  ✓ camera.py — 28/28  (интринсики, дисторсия, проекция)
  ✓ config.py — 27/28  (сериализация, валидация; 1 пропущен)
  ✓ geometry.py — 32/32 (кватернионы, SE(3), чеиральность)
  ✓ math_utils.py — 25/25 (ATE, RPE, Umeyama)
  ✓ mapping.py — 16/30  (14 fail, см. «Известные проблемы»)
  ✓ vo.py — 6/19        (13 fail, см. «Известные проблемы»)
  ✓ integration.py — 7/7
```

---

## 5. Обнаруженные сложности и их решения

### 5.1 Критическое несоответствие разрешений

**Проблема:** `VideoFileSource` возвращал кадры в исходном разрешении видео (1280×720), но матрица камеры $K$ вычислялась для 640×480. Ключевые точки детектились на 1280×720, а Essential Matrix использовала интринсики для 640×480. Результат: **0 % успеха трекинга** с первого кадра.

**Решение:** `VideoFileSource` теперь принимает `output_width` и `output_height`, а `get_frame()` ресайзит кадр через `cv2.INTER_AREA`. Интринсики и изображение теперь согласованы.

**Файл:** `src/data_io/video_source.py`

### 5.2 Frame skip = 0 замораживал GUI

**Проблема:** В worker'е GUI: `self._frame_idx += self.config.performance.frame_skip`. При `frame_skip = 0` (обработка каждого кадра) индекс застревал: $0 + 0 = 0$.

**Решение:** `self._frame_idx += 1 + self.config.performance.frame_skip`. Теперь:
- `frame_skip = 0` → шаг 1 (каждый кадр)
- `frame_skip = 1` → шаг 2 (каждый второй)

**Файл:** `src/gui/main_window.py`

### 5.3 Неправильная композиция поз в VO

**Проблема:** При вычислении $T_{\text{world→curr}} = T_{\text{world→prev}} \cdot T_{\text{rel}}$ порядок умножения матриц был неверным. Для world-to-camera поз правильное соотношение: $T_{\text{world→curr}} = T_{\text{rel}} \cdot T_{\text{world→prev}}$.

**Обоснование:** `cv2.recoverPose` возвращает $R, t$ такие что $X_{\text{cam, curr}} = R \cdot X_{\text{cam, prev}} + t$, т. е. $T_{\text{rel}}$ действует на координаты в системе предыдущей камеры. Подстановка:

$$
X_{\text{cam, curr}} = T_{\text{rel}} \cdot X_{\text{cam, prev}} = T_{\text{rel}} \cdot (T_{\text{world→prev}} \cdot X_{\text{world}}) = (T_{\text{rel}} \cdot T_{\text{world→prev}}) \cdot X_{\text{world}}
$$

**Решение:** Исправлен порядок умножения в трёх методах: `initialize()`, `estimate_pose_essential()`, `estimate_pose_essential_with_ref()`.

**Файл:** `src/core/vo.py`

### 5.4 Зеркальное отражение траектории относительно вокселей

**Проблема:** Визуализация брала $T[:3, 3]$ напрямую как позицию камеры, но для world-to-camera матрицы это **трансляция**, а не позиция. Истинная позиция камеры в мировых координатах:

$$
X_{\text{cam, world}} = -R^\top t
$$

Аналогичная ошибка была в отображении фрустумов камеры.

**Решение:**
- Траектория: $X_{\text{cam, world}} = -R^\top t$
- Фрустумы: применяется обратный transform $X_{\text{world}} = R^\top X_{\text{local}} + (-R^\top t)$

**Файл:** `src/gui/visualization3d.py`

### 5.5 Деградация производительности визуализации

**Проблема:** Воксельная сетка создавала **отдельный `GLMeshItem`** для каждой ячейки (до 5000 мешей, каждый с 8 вершинами и 12 треугольниками). OpenGL рендеринг замедлялся экспоненциально.

**Решение:**
1. Один `GLScatterPlotItem` вместо тысяч мешей
2. Векторизация цветов через numpy masking
3. Лимит 2000 ячеек (top по плотности)
4. Фрустумы: 3 вместо 8
5. Обновление тяжёлых сигналов: раз в 1 с вместо 0.5 с
6. Точки карты: сабсэмплинг до 3000

**Файл:** `src/gui/visualization3d.py`, `src/gui/main_window.py`

### 5.6 Неработающая кнопка «Select Source»

**Проблема:** Незамеченный импорт `from data_io.video_source import CameraSource` (без `src.` префикса).

**Решение:** Все импорты приведены к формату `from src.*`.

### 5.7 `AttributeError: 'SLAMTracker' object has no attribute '_last_image'`

**Проблема:** GUI обращался к несуществующему атрибуту. Worker не передавал изображение в основной поток.

**Решение:** Worker теперь добавляет `result["image"] = image.copy()`, а GUI читает изображение из результата.

### 5.8 Масштабная неоднозначность

**Фундаментальное ограничение:** Монокулярная камера **не может** определить абсолютный масштаб. Масштаб фиксируется произвольно по первой паре кадров (baseline ≈ 1 в относительных единицах). Для получения метрических величин необходима калибровка по эталонному объекту или данные IMU (не используются).

---

## 6. Известные проблемы, требующие исправления

### 6.1 Unit-тесты mapping.py и vo.py (25 failing)

**Суть:** Часть unit-тестов написана для другой версии API (ожидают методы `vo.process_frame()`, `mgr.find_3d_2d_correspondences()`, `mgr.update_last_keypoints()`, параметр `min_keyframe_distance` и т. д.). Текущая реализация использует другой интерфейс.

**Приоритет:** Средний — не влияет на работоспособность, но мешает CI.

**Что сделать:** Переписать тесты под текущий API или добавить совместимость.

### 6.2 Отсутствие Bundle Adjustment

**Суть:** BA отключён (`ba_frequency: 0`) для производительности на CPU. Без BA накапливается дрейф позы — типичная проблема монокулярного VO.

**Приоритет:** Низкий для CPU-режима, высокий если планируется GPU.

**Что сделать:** Реализовать инкрементальный BA через `scipy.sparse.least_squares` для окна из последних 10–15 ключевых кадров.

### 6.3 Замыкание петель (Loop Closure) отключено

**Суть:** Loop closure использует метод HOG, который ненадёжен без глубоких признаков (NetVLAD). На CPU HOG даёт много ложных срабатываний.

**Приоритет:** Низкий для indoor FPV (короткие полёты), средний для длинных последовательностей.

**Что сделать:** Интегрировать NetVLAD или DBoW2 при наличии GPU.

### 6.4 Нет коррекции масштаба

**Суть:** Монокулярный SLAM не знает абсолютного масштаба. При быстрых движениях дрона Essential Matrix может давать некорректную оценку глубины.

**Приоритет:** Средний.

**Что сделать:** Добавить эвристическую коррекцию масштаба по известному размеру объектов или интегрировать IMU (если доступна).

### 6.5 Дрейф при длительных полётах

**Суть:** Без BA и loop closure траектория постепенно накапливает ошибку. На 707 кадрах дрейф ещё малозаметен, но на тысячах кадров будет значительным.

**Приоритет:** Средний.

### 6.6 QObject::killTimer warning

**Суть:** `QObject::killTimer: Timers cannot be stopped from another thread` — предупреждение PyQt6 при остановке worker-потока. Не влияет на функциональность, но сигнализирует о некорректном управлении таймером из чужого потока.

**Приоритет:** Низкий — косметический.

**Что сделать:** Перенести остановку таймера в слот worker'а через queued connection.

### 6.7 Обработка ошибок при релокализации

**Суть:** При потере трекинга релокализация перебирает последние 15 ключевых кадров последовательно. При быстром движении дрона это может быть недостаточно.

**Приоритет:** Средний.

**Что сделать:** Расширить окно релокализации, добавить глобальный поиск по всем ключевым кадрам.

---

## 7. Запуск

### 7.1 CLI (без GUI, быстрее)

```bash
venv\Scripts\python -m src.main --source video --video-path "test_video.mp4"
```

### 7.2 GUI

```bash
venv\Scripts\python -m src.main --gui
```

### 7.3 С параметрами

```bash
# Обработать 200 кадров с логированием DEBUG
venv\Scripts\python -m src.main --source video --video-path "test_video.mp4" --max-frames 200 --log-level DEBUG

# Пропускать каждый второй кадр
venv\Scripts\python -m src.main --source video --video-path "test_video.mp4" --frame-skip 1
```

### 7.4 Тесты

```bash
# Все тесты
venv\Scripts\python -m pytest tests/ -v

# Только интеграционные
venv\Scripts\python -m pytest tests/tests/test_integration.py -v
```

---

## 8. Структура файлов

```
monocular-vo-slam/
├── config.yaml              # Параметры системы
├── pyproject.toml           # Зависимости, метаданные
├── requirements.txt         # Pip-зависимости
├── test_video.mp4           # Тестовое видео (FPV дрон, indoor)
├── output/
│   └── trajectory.txt       # Результат (TUM format)
├── src/
│   ├── __init__.py
│   ├── config.py            # Конфигурация (dataclass, YAML)
│   ├── main.py              # Точка входа (CLI + GUI)
│   ├── core/
│   │   ├── tracker.py       # SLAMTracker (координатор)
│   │   ├── vo.py            # VisualOdometry (essential, PnP, triangulation)
│   │   ├── features.py      # ORB / LightGlue extractor
│   │   ├── mapping.py       # MapManager, Keyframe, OccupancyGrid
│   │   ├── camera.py        # CameraModel (intrinsics, distortion)
│   │   ├── loop_closure.py  # Loop closure (HOG, placeholder)
│   │   └── optimization.py  # Optimization utilities
│   ├── data_io/
│   │   ├── video_source.py  # VideoFileSource, CameraSource, DatasetSource
│   │   ├── dataset.py       # TUM dataset reader
│   │   └── trajectory_io.py # TUM trajectory I/O
│   ├── gui/
│   │   ├── main_window.py   # MainWindow, SLAMWorker
│   │   ├── visualization3d.py # 3D OpenGL visualization
│   │   ├── settings_dialog.py
│   │   └── source_dialog.py
│   ├── slam_logging/
│   │   ├── runtime_logger.py  # FPS, counters
│   │   └── slam_logger.py     # SLAM events
│   ├── utils/
│   │   ├── geometry.py      # SE(3), quaternions, skew-symmetric
│   │   ├── math_utils.py    # Umeyama, ATE, RPE
│   │   └── profiler.py      # Performance profiling
│   └── evaluation/
│       ├── evaluation.py    # Evaluation pipeline
│       ├── metrics.py       # EvaluationMetrics
│       └── baselines.py     # Baseline comparision
└── tests/
    └── tests/
        ├── conftest.py
        ├── test_camera.py
        ├── test_config.py
        ├── test_geometry.py
        ├── test_integration.py
        ├── test_mapping.py
        ├── test_math_utils.py
        └── test_vo.py
```

---

## 9. Зависимости

| Пакет | Версия | Назначение |
|---|---|---|
| numpy | ≥ 2.0 | Матричные операции |
| opencv-python | ≥ 4.10 | ORB, Essential Matrix, PnP, триангуляция |
| scipy | ≥ 1.14 | SVD, оптимизация |
| PyQt6 | ≥ 6.7 | GUI |
| pyqtgraph | ≥ 0.13 | 3D визуализация (OpenGL) |
| PyOpenGL | ≥ 3.1 | OpenGL bindings |
| pyyaml | ≥ 6.0 | Конфигурация |
| tqdm | ≥ 4.66 | Progress bars |