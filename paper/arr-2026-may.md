# ACL ARR 2026 May — Submission 13449

Записано 25.12.2026 с ленты OpenReview. В дампе были **наши ответы** (Official Comment / Author-Editor Confidential); полный текст рецензий не попал — формулировки W/C восстановлены из заголовков ответов.

- **Venue:** ACL ARR 2026 May → preferred EMNLP
- **Title:** SAE-Based Representations for MoE Experts
- **Authors:** Zakharov Fedor, Andrey V. Galichin, Oleg Rogov
- **Paper type:** Long
- **Area:** Interpretability and Analysis of Models for NLP
- **TLDR (как в форме):** SAE-based expert representations capture semantic specialization in MoE models and enable pruning that preserves twice the performance of load-based baselines on domain-specific benchmarks.

Три независимых рецензента (нумерация наша). Confidential-комменты авторам/редактору — копия официальных ответов рецензенту 1, сюда не дублировал.

Открытые пункты на момент follow-up: GSM8K random-cluster ablation на высоких ratio (~51–62%) ещё «To be done».

---

## Рецензент 1 — circular evidence / атрибуция pruning

### Weaknesses

**W1. Circular evidence: routing probing / NMD alignment may reflect routing, not semantics**

Ответ: recovering routing decisions was not a starting assumption but evidence that SAE features carry information relevant to expert behavior.

**W2. Pruning gains are hard to attribute — more ablations needed**

Ответ: load-only уже в статье (baseline §5.2, кривые §5.3). Load + random clusters тогда ещё считали (результаты — follow-up ниже). SAE clusters without anchors и anchors without SAE clustering оставляют Stage 2 неопределённым: кластеры ранжируются по сходству с якорем, в низкосходных кластерах оставляют только ближайшего к якорю эксперта. Без одной из частей этот шаг не определён.

**W3. Semantic clustering evidence is weak — only LLM summaries, no human validation**

Ответ: интерпретации через Delphi (`https://github.com/EleutherAI/delphi`, Paulo et al., 2024); automated feature interpretation — стандарт в interpretability, меньше ручной разметки.

**W4. Narrow scope — one model, gains mostly on FinQA/GSM8K only**

Ответ: зависимость от корпуса SAE и домена разобрана на PubMedQA и MMLU. Другие модели упираются в compute. Claims сузили в тексте.

### Comments

**C1. Add direct behavioral/semantic validation of expert profiles beyond routing recovery** → см. W3.

**C2. Add ablations: load only; load + random clusters; SAE clusters w/o anchors; anchors w/o SAE clustering; different clustering methods; no-PCA** → см. W2.

**C3. Show representative SAE features, token examples, expert examples per cluster; human validation**

Ответ: примеры когерентности внутри кластеров.

- Numerical (cluster 1): latent 1954 (expert 8) — токен «9» в годах/датах; latent 8546 (expert 7) — «0» в числовых данных; latent 13919 (experts 8, 34, 49) — math/technical notation.
- Conversational (cluster 0): latent 7396 (expert 44) — «you»; latent 18934 (experts 11, 44, 50) — «I»; latent 49773 (expert 44) — «we» в коллективных решениях.

Интерпретации Delphi, см. W3.

**C4. Test stability across more models, layers, SAE training settings**

Ответ: представления уже по слоям 12–24 (§3.6). Routing probing (§4.1) и clustering (§4.3) на отдельных слоях для читаемых фигур. Стабильность по слоям — pruning по всему диапазону 12–24 (§5). Другие SAE-конфиги и архитектуры — future work; кандидаты либо мало экспертов (Mixtral-8x7B, 8), либо заметно больше (Qwen3-30B-A3B ~2×, Mixtral ~3–4× vs Qwen1.5-MoE-A2.7B). В Limitations.

**C5. Weaken pruning/compression claim unless attribution experiments and baselines are strengthened**

Ответ: compression claims смягчили; оценка — валидация SAE-guided против load baseline, не fully optimized compression.

**C6. Writing: "and 1 others" in references; grammar and formatting issues**

Ответ: библиографию и grammar/formatting pass поправили.

### Follow-up: load + random clusters (W2 / C2)

SAE-кластеры заменены случайным разбиением экспертов, остальное без изменений. В скобках — фактический removal ratio прогона.

**FinQA (number_match)**

| Removal ratio | Load-based only | Random cluster | Proposed (SAE) |
|---:|---:|---:|---:|
| ~4%  | ~15.00 (0.0%) | 13.25 (2.9%)  | 15.43 (4.9%)  |
| ~9%  | 12.73 (10.0%) | 12.82 (8.9%)  | 15.78 (8.5%)  |
| ~14% | 12.38 (15.0%) | 12.73 (12.5%) | 15.78 (14.9%) |
| ~19% | 9.94 (20.0%)  | 6.02 (18.1%)  | 15.34 (18.6%) |
| ~25% | 8.72 (25.0%)  | 5.32 (26.2%)  | 15.78 (22.9%) |
| ~30% | 7.15 (30.0%)  | 5.32 (30.8%)  | 13.69 (28.3%) |
| ~35% | 6.45 (35.0%)  | 5.06 (35.0%)  | 13.16 (34.3%) |
| ~40% | 5.75 (40.0%)  | 4.01 (41.2%)  | 7.85 (39.0%)  |
| ~45% | 6.02 (45.0%)  | 5.06 (45.3%)  | 6.97 (45.6%)  |
| 50%  | 5.93 (50.0%)  | —             | —             |
| 60%  | 4.71 (60.0%)  | —             | —             |
| 70%  | 4.27 (70.0%)  | —             | —             |
| 80%  | 2.62 (80.0%)  | —             | —             |

**GSM8K (exact_match)**

| Removal ratio | Load-based only | Random cluster | Proposed (SAE) |
|---:|---:|---:|---:|
| 10%  | 54.97 (10.0%) | —             | —             |
| 15%  | 47.16 (15.0%) | —             | —             |
| 20%  | 43.52 (20.0%) | —             | —             |
| 25%  | 41.47 (25.0%) | —             | —             |
| ~31% | 32.52 (30.0%) | 33.36 (31.1%) | —             |
| ~35% | 17.29 (35.0%) | 11.14 (35.3%) | 30.40 (33.5%) |
| ~37% | 17.29 (35.0%) | 11.98 (37.5%) | 30.02 (36.9%) |
| ~41% | 15.16 (40.0%) | 4.70 (41.8%)  | 26.99 (40.7%) |
| ~44% | 15.16 (40.0%) | 2.95 (47.1%)  | 25.25 (44.2%) |
| ~47% | 5.08 (50.0%)  | 2.95 (47.1%)  | 22.44 (47.1%) |
| ~51% | 5.08 (50.0%)  | To be done    | 20.55 (51.1%) |
| ~53% | 5.08 (50.0%)  | To be done    | 10.01 (53.3%) |
| ~56% | 2.73 (60.0%)  | To be done    | 7.73 (56.1%)  |
| ~59% | 2.73 (60.0%)  | To be done    | 2.65 (58.8%)  |
| ~62% | 2.73 (60.0%)  | To be done    | 1.90 (62.1%)  |
| 70%  | 1.82 (70.0%)  | —             | —             |
| 80%  | 0.99 (80.0%)  | —             | —             |

Вывод в follow-up: random clusters не дают выигрыша над load (на малых ratio сравнимы: FinQA ~9% 12.82 vs 12.73; GSM8K ~31% 33.36 vs 32.52), на больших ratio падают быстрее baseline (FinQA ~25% 5.32 vs 8.72; GSM8K ~41% 4.70 vs 15.16). SAE остаётся выше обоих (FinQA 15.78 при ~25%, GSM8K 22.44 при ~47%). Выигрыш от семантической структуры SAE, не от двухстадийной процедуры и не от cluster-level retention вообще.

---

## Рецензент 2 — narrative fragmentation / framework claims

### Weaknesses

**W1. Narrative fragmentation: interpretability and compression are concatenated, not integrated**

Ответ: обычный паттерн interpretability — downstream demo валидирует найденную структуру, не является равным вкладом. Пример: Bricken et al. 2023 (monosemanticity) — feature ablation / artificial activation как демонстрация, не core contribution. Pruning у нас — демонстрация, что SAE-интерпретации функционально значимы. Статья interpretability-first. Introduction и abstract переписали.

**W2. Insufficient pruning baselines**

Ответ: load baseline изолирует добавление семантики поверх usage. Сравнение по всей траектории на matched budgets. Не цель — fully optimized compression vs dedicated pruning. Claims подвинули (см. W3).

**W3. Limited downstream applications — claims over-promise a "framework"**

Ответ: abstract и title слегка завышали scope; claims сузили до interpretability-first, pruning как demonstration of utility.

**W4. Presentation and formatting errors**

Ответ: mid-sentence capitalization «our» (line 247); «NMD» не режется по строкам (line 284); определение μ_e до первого использования в §3.3; фигуры пересобрали в высоком разрешении.

**W5. No generalization across architectures — single model only**

Ответ: тот же набор кандидатов, что у рецензента 1 / C4 (Mixtral мало экспертов или 3–4× больше; Qwen3-30B-A3B ~2×). Future work, Limitations.

**W6. SAE and classifier training details are opaque — reproducibility issue**

Ответ: отдельный Training Details.

- SAE: sparsify, TopK k=100, expansion 32, Adam, FVU, default LR, DKYoon/SlimPajama-6B, ctx 1024, batch 8, до 4_000_000 примеров.
- Classifier (§4.1): logistic regression, L2, C=1.0, до 1000 итераций, 80/20 stratified.
- Seeds: 21.

---

## Рецензент 3 — input profile vs computation / reproducibility

### Weaknesses

**W1. Expert profile represents routed-input distribution, not expert computation**

Ответ: цель — описать эксперта распределением входов, которые ему роутятся; это семантически интерпретируемо в SAE. Сходство выходов на общих hidden states, например FFN_e(h), — дополнительная, функциональная мера. Future work; scope явно в Limitations.

**W2. SAE training details missing — major reproducibility issue**

Ответ: Training Details. sparsify (`https://github.com/EleutherAI/sparsify`), TopK k=100, expansion 32, Adam, FVU, default LR, SlimPajama-6B, ctx 1024, batch 8, до 4_000_000, decoder normalized. По одному SAE на слой 12–24. Seeds 21.

**W3. No comparison to simpler representation baselines**

Ответ: SAE не ради сырой predictive strength, а ради sparse/monosemantic базиса: описание, кластеризация и интерпретация на уровне признаков. Hidden-state means / expert output means плотные и запутанные — не держат feature-level interpretation, NMD и semantic clusters. Мотивацию прояснили в тексте.

**W4. Pruning baselines are too weak**

Ответ: load — стандарт для expert pruning в sparse MoE (Fedus et al., 2021; Lepikhin et al., 2020). Сравниваем по всей траектории, не в одной точке. Pruning валидирует информативность представлений, не fully optimized compression.

**W5. Single model / architecture — generalization unclear**

Ответ: см. W5 рецензента 2 / C6 ниже. Limitations.

### Comments

**C1. Why is same-token expert output similarity not used as dissimilarity metric?** → см. W1.

**C2. Add representation baselines: hidden-state means, key means, output means** → см. W3.

**C3. Add stronger pruning baselines** → см. W4.

**C4. Clarify pruning implementation**

Ответ: two-stage (§5.1, Algorithm 1). Stage 1: низкая утилизация по |T_e|. Stage 2: кластеры по сходству с dataset-specific якорем; в наименее похожих оставляют ближайшего к якорю, остальных режут. Гиперпараметры и якорь — §5.2.

**C5. Use independent validation set for hyperparameter selection; report on held-out test set**

Ответ: R и P_cluster не тюнятся под лучший score. Цель — не max compression quality, а как таск ведёт себя под pruning. R берётся с load-кривой в точке, где baseline начинает падать (usage режет task-relevant experts), не оптимизируется против нашего метода. P_cluster свипаем и показываем диапазон (§5.2), не одну рабочую точку. Якорь и оценка на disjoint data: 5 сэмплов из train split на якорь, метрики на held-out eval.

**C6. Add experiments on another MoE backbone or routing mechanism**

Ответ: желательно, упирается в compute (переобучение SAE-стека на более крупных MoE). См. W5. Future work.

**C7. Notation "mu_k(i)" in FC equation is undefined — provide formal definition**

Ответ: формальное определение μ_k(i) сразу после NMD (line 251), до первого использования.

**C8. Section organization: Section 3.6 experimental setup is buried inside method section**

Ответ: setup вынесли из method в отдельную секцию.
