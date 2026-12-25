# 📊 Анализ результатов экспериментов - Улучшения

## Резюме изменений

Добавлена полная поддержка анализа доверительных интервалов и дисперсии в результатах экспериментов.

---

## 📋 Формат сохранённых результатов

Каждый JSON-файл результатов содержит:

```json
{
  "results": {
    "task_name": {
      "metric_name,suffix": 0.044,              // Основное значение метрики
      "metric_name_stderr,suffix": 0.0091       // Стандартная ошибка
    }
  },
  "config": { /* ... */ },
  "model_args": { /* ... */ }
}
```

### Примеры ключей:
- **Значение метрики**: `"pass_at_1,none"` → `0.044`
- **Стандартная ошибка**: `"pass_at_1_stderr,none"` → `0.009`
- **Доверительный интервал**: `[значение - stderr, значение + stderr]`

---

## ✨ Новые функции

### 1. `analyze_result_format(report)`
**Назначение**: Выводит структуру результатов для каждого задания.

```python
analyze_result_format(report_10)
```

**Выход**:
```
📋 Task: gsm8k
   Количество метрик: 2
   • exact_match,flexible-extract = 0.250000 [значение]
   • exact_match_stderr,flexible-extract = 0.015000 [ошибка]
```

---

### 2. `plot_reports(reports, with_errors=True)`
**Назначение**: Визуализирует результаты всех метрик со стандартными ошибками.

**Параметры**:
- `reports`: Список ExperimentReport объектов
- `with_errors`: Отображать ли доверительные интервалы (по умолчанию True)

```python
plot_reports(baseline_reports, with_errors=True)
```

**Особенности**:
- Общий график со всеми метриками
- Отдельные подграфики для каждой метрики
- Error bars (полосы ошибок) на основе stderr
- Сетка для удобства чтения

---

### 3. `plot_baseline_vs_removal(baseline_reports, removal_reports, task_name)`
**Назначение**: Сравнивает baseline с removal экспериментами.

```python
gsm8k_removal_reports = [gsm8k_removal_10, gsm8k_removal_20, ...]
plot_baseline_vs_removal(baseline_reports, gsm8k_removal_reports, "gsm8k")
```

**Особенности**:
- Две линии: Baseline и Removal
- Доверительные интервалы для обеих кривых
- Разные цвета и маркеры для различия
- Заголовок с указанием задания

---

### 4. `create_results_summary_table(reports, task_names=None)`
**Назначение**: Создаёт таблицу со всеми результатами.

```python
summary_df = create_results_summary_table(baseline_reports)
```

**Столбцы таблицы**:
| Столбец | Значение |
|---------|----------|
| Pruned Ratio | Доля удалённых экспертов |
| Task | Название задания |
| Metric | Используемая метрика |
| Value | Значение метрики |
| StdErr | Стандартная ошибка |
| CI Lower | Нижняя граница доверительного интервала |
| CI Upper | Верхняя граница доверительного интервала |

---

### 5. `visualize_confidence_intervals(reports, task_name)`
**Назначение**: Горизонтальная диаграмма доверительных интервалов.

```python
visualize_confidence_intervals(baseline_reports, "gsm8k")
```

**Особенности**:
- Горизонтальные полосы с error bars
- Цветовое кодирование по степени прунинга
  - 🟢 Зелёный = хороший результат
  - 🔴 Красный = плохой результат
- Y-ось: уровень прунинга
- X-ось: значение метрики

---

### 6. `analyze_uncertainty_statistics(reports)`
**Назначение**: Анализирует распределение стандартных ошибок.

```python
uncertainty_stats = analyze_uncertainty_statistics(baseline_reports)
```

**Статистики для каждой метрики**:
- `min`: Минимальная стандартная ошибка
- `max`: Максимальная стандартная ошибка
- `mean`: Средняя стандартная ошибка
- `median`: Медиана стандартной ошибки
- `std`: Стандартное отклонение стандартной ошибок
- `count`: Количество экспериментов

**Визуализация**: Гистограммы распределения для каждой метрики

---

## 🔧 Обновления класса `ExperimentReport`

### Новый метод: `get_stderr(task, metric)`
**Назначение**: Извлекает стандартную ошибку для метрики.

```python
report = ExperimentReport.from_file("results.json")
value = report.get_value("gsm8k", "exact_match,flexible-extract")
stderr = report.get_stderr("gsm8k", "exact_match,flexible-extract")

print(f"Value: {value:.4f} ± {stderr:.4f}")
```

**Логика работы**:
- Автоматически преобразует ключ метрики в ключ stderr
- Например: `"pass_at_1,none"` → `"pass_at_1_stderr,none"`
- Возвращает `None` если стандартной ошибки не найдено

---

## 📈 Как интерпретировать доверительные интервалы

### Понимание стандартной ошибки
- **SE (Standard Error)** = стандартное отклонение / √(количество образцов)
- **Доверительный интервал 95%** ≈ Значение ± 1.96 × SE
- **Доверительный интервал 68%** ≈ Значение ± SE (одна стандартная ошибка)

### На графиках
- **Центр точки/линии**: Точечная оценка метрики
- **Полосы ошибок** (error bars): Диапазон неопределённости

### Интерпретация пересечений
- **Если интервалы не пересекаются**: Вероятна значимая разница
- **Если интервалы пересекаются**: Нельзя однозначно сказать о разнице

---

## 🚀 Примеры использования

### Быстрый анализ
```python
# 1. Посмотреть все результаты в таблице
summary = create_results_summary_table(baseline_reports)

# 2. Визуализировать со стандартными ошибками
plot_reports(baseline_reports, with_errors=True)

# 3. Анализ неопределённости
stats = analyze_uncertainty_statistics(baseline_reports)
```

### Сравнение экспериментов
```python
# Сравнить baseline с removal для GSM8K
gsm8k_removal = [gsm8k_removal_10, gsm8k_removal_20, ...]
plot_baseline_vs_removal(baseline_reports, gsm8k_removal, "gsm8k")

# Для MBPP
mbpp_removal = [mbpp_removal_10, mbpp_removal_20, ...]
plot_baseline_vs_removal(baseline_reports, mbpp_removal, "mbpp")
```

### Детальная визуализация
```python
# Горизонтальная диаграмма с доверительными интервалами
visualize_confidence_intervals(baseline_reports, "humaneval")

# Анализ структуры результатов
analyze_result_format(report_10)
```

---

## 📝 Рекомендации по анализу

1. **Начните со сводной таблицы**: `create_results_summary_table()`
2. **Визуализируйте все метрики**: `plot_reports()`
3. **Анализируйте неопределённость**: `analyze_uncertainty_statistics()`
4. **Сравните конкретные наборы**: `plot_baseline_vs_removal()`
5. **Детальная визуализация по задачам**: `visualize_confidence_intervals()`

---

## 🔍 Технические детали

### Обработка отсутствующих значений
- Если `stderr = None`, по умолчанию используется `0.0`
- Значения `NaN` пропускаются при анализе

### Сортировка данных
- По умолчанию данные сортируются по `mean_pruned_ratio` (возрастание)
- Это обеспечивает последовательное отображение от низкого до высокого прунинга

### Цветовые схемы
- Error bars: `matplotlib.pyplot.cm.RdYlGn_r` (красный-жёлтый-зелёный)
- Baseline: синий (`#1f77b4`)
- Removal: оранжевый (`#ff7f0e`)

---

## 📚 Дополнительные ресурсы

- JSON с результатами находятся в: `scoring/results/`
- Каждый эксперимент имеет собственный JSON-файл с timestamp
- Множество JSON-файлов можно объединить: `ExperimentReport.from_dir()`

