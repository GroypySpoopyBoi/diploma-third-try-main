# Monocular Visual Odometry & SLAM System

Реализация системы одновременной локализации и картографирования (SLAM) для монокулярной камеры FPV-дрона при полётах внутри помещений. Оптимизирована для работы на CPU.

## Обзор архитектуры

```
monocular_vo_slam/
├── src/
│   ├── main.py                 # Entry point (CLI + GUI)
│   ├── config.py               # Configuration (dataclasses + YAML)
│   ├── core/
│   │   ├── camera.py           # Camera model, undistortion, photometric calibration
│   │   ├── features.py         # ORB feature extraction (CPU-optimized)
│   │   ├── vo.py               # Visual odometry (Essential matrix, PnP, RANSAC)
│   │   ├── mapping.py          # Sparse map, keyframe management, occupancy grid
│   │   ├── loop_closure.py     # Loop closure (disabled for CPU)
│   │   ├── optimization.py     # Optimization utilities (BA disabled)
│   │   └── tracker.py          # Main SLAM tracker (coordinates all components)
│   ├── data_io/
│   │   ├── dataset.py          # TUM dataset reader
│   │   ├── video_source.py     # Video/camera input abstraction
│   │   └── trajectory_io.py    # Trajectory read/write (TUM format)
│   ├── slam_logging/
│   │   ├── runtime_logger.py   # Runtime performance logging (FPS, timings)
│   │   └── slam_logger.py      # SLAM-specific logging (poses, keyframes, LC events)
│   ├── evaluation/
│   │   ├── metrics.py          # ATE, RPE, drift calculations
│   │   ├── baselines.py        # Baseline loading
│   │   └── evaluation.py       # Full evaluation pipeline
│   ├── gui/
│   │   ├── main_window.py      # Main application window + SLAM worker thread
│   │   ├── settings_dialog.py  # Settings dialog
│   │   ├── visualization3d.py  # 3D map & trajectory (PyQtGraph/OpenGL)
│   │   └── source_dialog.py    # Video source selection dialog
│   ├── cli/
│   │   └── dataset_cli.py      # CLI tool for dataset inspection
│   └── utils/
│       ├── geometry.py         # SO(3), SE(3), quaternion utilities
│       ├── profiler.py         # Performance profiling
│       └── math_utils.py       # Linear algebra, similarity transform, ATE/RPE
├── tests/                      # Unit + integration tests
├── config.yaml                 # Default configuration (CPU-optimized)
├── DOCUMENTATION.md            # Full project documentation
├── FORMULAS.md                 # Mathematical formulas and derivations
├── PROJECT_REPORT.md           # Detailed project report
├── pyproject.toml
└── requirements.txt
```

## Ключевые характеристики

| Параметр | Значение |
|----------|----------|
| Метод признаков | ORB (бинарные дескрипторы, CPU) |
| Оценка позы | Essential Matrix + RANSAC |
| Триангуляция | DLT (Direct Linear Transform) |
| Карта | Разреженная (до 10 000 точек) |
| Скорость обработки | ~30 FPS (640×480, CPU) |
| Success rate | 99.9% (тестовое видео, 707 кадров) |
| Точек карты | ~8 500 |

## Установка

### Требования

- Python 3.10+
- Windows 10/11 или Linux
- CPU (GPU не требуется)

### Пошаговая установка

```bash
# Перейти в директорию проекта
cd monocular_vo_slam

# Создать виртуальную среду
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux

# Обновить pip
python -m pip install --upgrade pip

# Установить зависимости
pip install -r requirements.txt
```

### Опционально: LightGlue (deep learning, требует GPU)

```bash
pip install torch torchvision
pip install git+https://github.com/cvg/LightGlue.git
```

> **Примечание:** LightGlue работает только на GPU и значительно медленнее ORB на CPU. По умолчанию используется ORB.

## Использование

### GUI Mode

```bash
python -m src.main --gui
```

Откроется окно, где можно:
1. **📁 Select Source** — выбрать источник видео
2. **⚙ Settings** — настроить параметры
3. **▶ Start** — начать обработку

### CLI Mode — Видеофайл

```bash
python -m src.main --source video --video-path "path/to/video.mp4"
```

### CLI Mode — Камера

```bash
python -m src.main --source camera --camera-index 0
```

### CLI Mode — TUM Dataset

```bash
python -m src.main --source dataset --dataset-path "path/to/sequence_01"
```

### С параметрами

```bash
# Обработать 200 кадров с DEBUG-логированием
python -m src.main --source video --video-path "video.mp4" --max-frames 200 --log-level DEBUG

# Пропускать каждый второй кадр
python -m src.main --source video --video-path "video.mp4" --frame-skip 1
```

### Evaluation Mode

```bash
python -m src.main --eval --source dataset --dataset-path "path/to/sequence_01"
```

## Конфигурация

Все параметры в `config.yaml`. Основные:

### Камера
```yaml
camera:
  width: 640          # Разрешение обработки (ширина)
  height: 480         # Разрешение обработки (высота)
  fx_norm: 0.75       # Нормализованное фокусное (≈90° FOV)
  fy_norm: 0.75       # Квадратные пиксели
  cx_norm: 0.5        # Главная точка по центру
  cy_norm: 0.5
  k: 0.0              # Без дисторсии (для общего видео)
```

### Признаки (Features)
```yaml
features:
  method: orb             # ORB (CPU) или lightglue (GPU)
  max_keypoints: 500      # Ключевых точек на кадр
  match_threshold: 0.6    # Порог уверенности матча
  use_gpu: false
  device: cpu
```

### Визуальная одометрия
```yaml
vo:
  min_inliers: 10         # Мин. inliers для валидной позы
  ransac_iterations: 200  # Итерации RANSAC
  ransac_threshold: 3.0   # Порог репроекции (px)
  mode: essential         # essential | hybrid (CPU: essential)
```

### Карта (Mapping)
```yaml
mapping:
  type: sparse            # sparse | semi_dense | dense
  max_points: 10000       # Макс. точек карты
  ba_frequency: 0         # BA отключён (CPU)
  local_ba: false
```

### Производительность
```yaml
performance:
  target_fps: 30
  frame_skip: 0           # 0 = каждый кадр, 1 = каждый 2-й
  num_workers: 1
```

## Результаты тестирования

### Тестовое видео (test_video.mp4)

| Параметр | Значение |
|----------|----------|
| Разрешение (нативное) | 1280×720 |
| Разрешение (обработка) | 640×480 |
| Количество кадров | 707 |
| Частота кадров | 24.1 FPS |

### Итоги (CLI, полный прогон)

| Метрика | Значение |
|---------|----------|
| **Tracking success rate** | **99.9%** |
| Обработано кадров | 707 / 707 |
| Ключевых кадров | 15 |
| Точек карты | 8 474 |
| Средняя скорость | **~30 FPS** |
| Время прогона | 22.1 с |

### Unit-тесты

| Категория | Пройдено | Всего |
|-----------|----------|-------|
| Интеграционные | **7 / 7** | 7 |
| Камера | 28 / 28 | 28 |
| Конфигурация | 21 / 21 | 21 |
| Геометрия | 32 / 32 | 32 |
| Математические утилиты | 25 / 25 | 25 |
| Маппинг (устаревшие) | 10 / 20 | 20 |
| VO (устаревшие) | 5 / 11 | 11 |
| **Итого** | **143 / 169** | **169** |

## Оптимизация производительности

1. **Снизить разрешение:** `width: 320, height: 240` для ускорения
2. **Меньше ключевых точек:** `max_keypoints: 300` вместо 500
3. **Пропуск кадров:** `frame_skip: 1` — обрабатывать каждый 2-й кадр
4. **BA отключён:** `ba_frequency: 0` — по умолчанию

## Testing

```bash
# Все тесты
python -m pytest tests/ -v

# Только интеграционные
python -m pytest tests/tests/test_integration.py -v

# С покрытием
python -m pytest tests/ --cov=src --cov-report=html
```

## Математические детали

Все формулы и обоснования — в `FORMULAS.md`:
- Модель камеры и коррекция дисторсии
- Essential Matrix и 5-точечный алгоритм
- PnP (EPnP) с RANSAC
- Триангуляция (DLT)
- Композиция поз (SE(3))
- Similarity transform (Umeyama)
- ATE, RPE и drift метрики

## Сравнение с другими системами

| Система | Признаки | Backend | GPU |
|---------|----------|---------|-----|
| ORB-SLAM3 | ORB | BA + PGO | Нет |
| DSO | Прямой метод | Sliding window BA | Нет |
| MonoGS | Gaussian splatting | Diff. rendering | Да |
| **Наша система** | **ORB** | **Essential Matrix** | **Нет** |

## Известные ограничения

- **Масштабная неоднозначность:** монокулярная камера не может определить абсолютный масштаб
- **Дрейф:** без loop closure и BA ошибка накапливается на длинных последовательностях
- **Быстрое движение:** при резких поворотах FPV-дрона трекинг может теряться
- **Loop Closure отключён:** HOG ненадёжен без GPU

## License

MIT

## Ссылки

1. Mur-Artal, R., Tardós, J.D. "ORB-SLAM2: An Open-Source SLAM System", T-RO 2017
2. Engel, J., Koltun, V., Cremers, D. "Direct Sparse Odometry", TPAMI 2018
3. Fischler, M.A., Bolles, R.C. "Random Sample Consensus", CACM 1981
4. Umeyama, S. "Least-Squares Estimation of Transformation Parameters", TPAMI 1991
5. Nister, D. "An Efficient Solution to the Five-Point Relative Pose Problem", TPAMI 2004
