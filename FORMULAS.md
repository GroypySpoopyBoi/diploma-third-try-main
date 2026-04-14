# SLAM System — Формулы и Математическое Обоснование

## 1. Камерная Модель (Pinhole Model)

### 1.1 Нормализованные координаты

Для точки в изображении $(u, v)$ нормализованные координаты:

$$x = \frac{u - c_x}{f_x}, \quad y = \frac{v - c_y}{f_y}$$

где $f_x = f_x^{norm} \cdot W$, $f_y = f_y^{norm} \cdot H$, $c_x = c_x^{norm} \cdot W$, $c_y = c_y^{norm} \cdot H$.

Для FPV-дрона без калибровки (приближённо, FOV ≈ 90°):

$$f_x \approx 0.75 \cdot W, \quad f_y \approx 0.75 \cdot H, \quad c_x = 0.5 \cdot W, \quad c_y = 0.5 \cdot H$$

### 1.2 Искажение (Distortion) — DSO Polynomial Model

Радиус искажения:

$$r_u = \sqrt{x^2 + y^2}$$
$$r_d = r_u \cdot (1 + k \cdot r_u^2)$$

Масштабный коэффициент:
$$s = \frac{r_d}{r_u}$$

Исправленные координаты:
$$u' = x \cdot s \cdot f_x + c_x$$
$$v' = y \cdot s \cdot f_y + c_y$$

Для общего видео $k = 0$, искажение отсутствует.

### 1.3 Матрица Камеры

$$K = \begin{pmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{pmatrix}$$

Проекция 3D → 2D:

$$\begin{pmatrix} u \\ v \\ 1 \end{pmatrix} \sim K \begin{pmatrix} X/Z \\ Y/Z \\ 1 \end{pmatrix} = \begin{pmatrix} f_x \cdot X/Z + c_x \\ f_y \cdot Y/Z + c_y \\ 1 \end{pmatrix}$$

Обратная проекция (2D → луч):

$$\mathbf{d} = \begin{pmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{pmatrix}, \quad \hat{\mathbf{d}} = \frac{\mathbf{d}}{\|\mathbf{d}\|}$$

---

## 2. Essential Matrix и Pose Estimation

### 2.1 Essential Matrix

Essential matrix $E$ связывает соответствующие нормализованные точки в двух кадрах:

$$\mathbf{x}_2^\top E \mathbf{x}_1 = 0$$

где $E = [t]_\times R$, $[t]_\times$ — кососимметричная матрица трансляции:

$$[t]_\times = \begin{pmatrix} 0 & -t_z & t_y \\ t_z & 0 & -t_x \\ -t_y & t_x & 0 \end{pmatrix}$$

### 2.2 RANSAC для Essential Matrix

Алгоритм:
1. Случайно выбрать 5 точек (минимальная 5-точечная конфигурация Nistér)
2. Вычислить $E$ из 5 точек
3. Подсчитать inliers: $\|\mathbf{x}_2^\top E \mathbf{x}_1\| < \tau$
4. Повторить $N$ раз, выбрать лучшую модель

Вероятность успеха:
$$P = 1 - (1 - w^n)^N$$

где $w$ — доля inliers, $n = 5$ (min points), $N$ — число итераций.

Для $w = 0.5$, $P = 0.999$: $N = \left\lceil\frac{\log(0.001)}{\log(1 - 0.5^5)}\right\rceil \approx 117$.

В реализации: `USAC_FAST` (OpenCV), fallback на `RANSAC`.

### 2.3 Decomposition Essential Matrix

`cv2.recoverPose` возвращает до 4 решений $(R, t)$. Выбирается по **cheirality constraint**:

$$Z_1 = (R_1 \mathbf{X} + t_1)_z > 0 \quad \land \quad Z_2 = (R_2 \mathbf{X} + t_2)_z > 0$$

Точки должны быть перед обеими камерами.

### 2.4 Композиция поз (Pose Composition)

**Критически важный раздел.**

Все позы хранятся как **world-to-camera** SE(3) матрицы:

$$T = \begin{pmatrix} R & t \\ 0 & 1 \end{pmatrix}, \quad X_{cam} = R \cdot X_{world} + t$$

`cv2.recoverPose` возвращает $R_{rel}, t_{rel}$, связывающие предыдущий и текущий кадры камеры:

$$X_{cam, curr} = R_{rel} \cdot X_{cam, prev} + t_{rel}$$

Подстановка $X_{cam, prev} = T_{world \to prev} \cdot X_{world}$:

$$X_{cam, curr} = T_{rel} \cdot (T_{world \to prev} \cdot X_{world}) = (T_{rel} \cdot T_{world \to prev}) \cdot X_{world}$$

Следовательно:

$$\boxed{T_{world \to curr} = T_{rel} \cdot T_{world \to prev}}$$

> **Внимание:** Порядок умножения — $T_{rel}$ слева, $T_{world \to prev}$ справа. Обратный порядок ($T_{world \to prev} \cdot T_{rel}$) является ошибкой.

**Позиция камеры в мировых координатах** (для визуализации):

$$X_{cam}^{world} = -R^\top t$$

> `T[:3, 3]` — это трансляция $t$, а НЕ позиция камеры.

---

## 3. PnP (Perspective-n-Point)

### 3.1 Формулировка

Дано: 3D точки $\{\mathbf{X}_i\}$ и 2D проекции $\{\mathbf{x}_i\}$
Найти: $R, t$ минимизирующие:

$$\min_{R,t} \sum_i \|\mathbf{x}_i - \pi(R\mathbf{X}_i + t)\|^2$$

где $\pi(X, Y, Z) = (f_x \cdot X/Z + c_x,\; f_y \cdot Y/Z + c_y)$ — проекция.

### 3.2 EPnP Algorithm

EPnP представляет 3D точки как взвешенную сумму 4 контрольных точек:

$$\mathbf{X}_i^w = \sum_{j=1}^{4} \alpha_{ij} \mathbf{C}_j^w, \quad \sum_j \alpha_{ij} = 1$$

Решается система $M\mathbf{x} = 0$ для нахождения $\mathbf{C}_j^c$ в камерной системе.

### 3.3 RANSAC + PnP

Для устойчивости к выбросам:
1. Случайно выбрать 6 точек (минимум для PnP)
2. Решить PnP (EPnP)
3. Подсчитать inliers: $\|\mathbf{x}_i - \pi(R\mathbf{X}_i + t)\| < \tau$
4. Выбрать решение с максимумом inliers

В реализации: `cv2.SOLVEPNP_EPNP` с `solvePnPRansac`.

---

## 4. Триангуляция

### 4.1 DLT (Direct Linear Transform)

Проекционные матрицы: $P_1 = K[I|0]$, $P_2 = K[R|t]$.

Из условия $\mathbf{x} \times (P\mathbf{X}) = 0$:

$$A \cdot \tilde{\mathbf{X}} = 0$$

где $\tilde{\mathbf{X}}$ — однородные координаты (4×1).

Решение через SVD: $\tilde{\mathbf{X}}$ — правый сингулярный вектор $A$, соответствующий наименьшему сингулярному значению.

### 4.2 Cheirality Check

После триангуляции:

$$(T_1 \cdot \tilde{\mathbf{X}})_z > 0 \quad \land \quad (T_2 \cdot \tilde{\mathbf{X}})_z > 0$$

Точка должна быть перед обеими камерами.

### 4.3 Фильтрация

Дополнительные проверки:
- Конечность координат: $\|\mathbf{X}\| < \infty$
- Глубина: $|Z| > 10^{-10}$
- Ограничение количества точек (до 20 за кадр, по наибольшему параллаксу)

---

## 5. Bundle Adjustment (отключён)

> **Статус:** BA отключён в конфигурации (`ba_frequency: 0`) для производительности на CPU.
> Ниже приведена теоретическая формулировка.

### 5.1 Формулировка

Минимизация суммарной ошибки репроекции:

$$\min_{\{R_j, t_j\}, \{\mathbf{X}_i\}} \sum_{j,i} \rho(\|\mathbf{x}_{ji} - \pi(R_j\mathbf{X}_i + t_j)\|^2)$$

где $\rho(\cdot)$ — робастная функция потерь (Huber).

### 5.2 Levenberg-Marquardt

$$(J^\top J + \lambda \cdot \text{diag}(J^\top J)) \Delta\mathbf{x} = -J^\top \mathbf{r}$$

### 5.3 Размерность

Для $m$ кадров и $n$ точек:
- Параметры камеры: 6 на кадр → $6m$
- Параметры точек: 3 на точку → $3n$
- Всего: $6m + 3n$

Сложность: $O((6m + 3n)^3)$, разреженный решатель снижает до $O(mn^2)$.

---

## 6. Loop Closure и Pose Graph (отключены)

> **Статус:** Loop closure отключён (`enabled: false`). HOG-дескрипторы ненадёжны без GPU.

### 6.1 Pose Graph

Целевая функция:

$$\min_{\{T_i\}} \sum_{(i,j) \in E} \| \log(T_{ij}^{-1} T_i^{-1} T_j) \|_\Sigma^2$$

### 6.2 Оптимизация

Gauss-Newton на многообразии SE(3):
1. Линеаризация
2. Решение: $H\Delta\mathbf{x} = -\mathbf{b}$
3. Обновление: $T_i \leftarrow T_i \cdot \exp(\Delta\xi_i)$

---

## 7. Similarity Transform (Umeyama / Horn's Method)

Для выравнивания оцениваемой траектории с ground truth:

$$\min_{R, s, \mathbf{t}} \sum_i \| \mathbf{y}_i - (s R \mathbf{x}_i + \mathbf{t}) \|^2$$

### 7.1 Решение

1. Центрирование: $\bar{\mathbf{x}} = \frac{1}{n}\sum \mathbf{x}_i$, $\bar{\mathbf{y}} = \frac{1}{n}\sum \mathbf{y}_i$
2. Ковариация: $\Sigma = \frac{1}{n}(\mathbf{X} - \bar{\mathbf{x}})^\top(\mathbf{Y} - \bar{\mathbf{y}})$
3. SVD: $U, S, V^\top = \text{SVD}(\Sigma)$
4. Rotation: $R = V^\top U^\top$ (с коррекцией отражения: если $\det(R) < 0$, $V^\top_{\text{last}} \leftarrow -V^\top_{\text{last}}$)
5. Scale: $s = \frac{\sum (\mathbf{Y} - \bar{\mathbf{y}}) \cdot (R(\mathbf{X} - \bar{\mathbf{x}}))}{\sum \|\mathbf{X} - \bar{\mathbf{x}}\|^2}$
6. Translation: $\mathbf{t} = \bar{\mathbf{y}} - s R \bar{\mathbf{x}}$

---

## 8. Метрики Оценки

### 8.1 ATE (Absolute Trajectory Error)

После выравнивания:

$$\text{ATE}_{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \| \mathbf{t}_i^{gt} - \mathbf{t}_i^{est} \|^2}$$

### 8.2 RPE (Relative Pose Error)

Относительная поза на интервале $\Delta$:

$$T_{rel}^{(i)} = T_i^{-1} T_{i+\Delta}$$

$$\text{RPE}_{trans} = \frac{1}{N-\Delta} \sum_{i=1}^{N-\Delta} \| \mathbf{t}_{rel,i}^{gt} - \mathbf{t}_{rel,i}^{est} \|$$

$$\text{RPE}_{rot} = \frac{1}{N-\Delta} \sum_{i=1}^{N-\Delta} \arccos\left(\frac{\text{tr}(R_{rel,i}^{gt\top} R_{rel,i}^{est}) - 1}{2}\right)$$

### 8.3 Drift

$$\text{Drift} = \frac{1}{M} \sum_{k=1}^{M} \frac{\| \mathbf{t}_{end}^{est} - \mathbf{t}_{start}^{est} \| - \| \mathbf{t}_{end}^{gt} - \mathbf{t}_{start}^{gt} \|}{\| \mathbf{t}_{end}^{gt} - \mathbf{t}_{start}^{gt} \|} \times 100\%$$

---

## 9. Сложность Алгоритмов (текущая реализация)

| Stage | Complexity | Notes |
|-------|-----------|-------|
| Feature Extraction (ORB) | $O(W \cdot H)$ | FAST детекция, BRIEF дескрипторы |
| Feature Matching | $O(N_1 \cdot N_2)$ | Brute-force Hamming, cross-check |
| Essential Matrix | $O(N)$ | RANSAC с 5-point алгоритмом |
| PnP + RANSAC | $O(M \cdot K)$ | $M$ точек, $K$ итераций, EPnP |
| Триангуляция | $O(N)$ | DLT (SVD 4×4) на точку |
| Occupancy Grid | $O(N)$ | Хэширование, prune при превышении |
| Keyframe Selection | $O(1)$ | Порог по трансляции + счётчик |

---

## 10. Теоретические Гарантии

### 10.1 Единственность Essential Matrix

5-точечный алгоритм даёт до 10 решений для $E$. RANSAC + cheirality filter выделяют единственное геометрически корректное.

### 10.2 Локальная Выпуклость PnP

EPnP — closed-form решение, не требует инициализации. Для refinement используется Gauss-Newton, сходящийся локально.

### 10.3 Масштабная Неоднозначность

Монокулярный SLAM **не может** определить абсолютный масштаб. Масштаб фиксируется произвольно по первой паре кадров (baseline ≈ 1 в относительных единицах). При наличии ground truth масштаб восстанавливается через similarity transform.

### 10.4 Drift без BA

Без bundle adjustment и loop closure ошибка позы накапливается монотонно. Для последовательностей >1000 кадров дрейф становится значительным.
