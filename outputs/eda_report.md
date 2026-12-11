# Name That LLM — Step 1 EDA Report

## 1. Dataset Overview

- **Train path**: `train.csv`, shape: `(2699, 31)`
- **Train columns**: `['id', 'prompt_id', 'text', 'model', 'lab', 'n_chars']` (mapped: `{'id': 'id', 'prompt_id': 'prompt_id', 'text': 'text', 'target': 'model'}`)
- **Missing values in train**: `{'id': 0, 'prompt_id': 0, 'text': 0, 'model': 0}`
- **Exact duplicate texts in train**: `0`
- **Test path**: `test.csv`, shape: `(3, 28)`
- **Test columns**: `['id', 'text', 'n_chars', 'n_words', 'avg_word_len', 'n_sents']` (mapped: `{'id': 'id', 'prompt_id': None, 'text': 'text', 'target': None}`)
- **Exact train/test text overlap**: `0`

## 2. Prompt Structure

- **Unique `prompt_id`s in train**: `150`
- **Rows per prompt value counts**: `{18: 149, 17: 1}`
- **Unique models per prompt value counts**: `{18: 149, 17: 1}`
- **Prompts with duplicate model entries**: `0`

## 3. Target Models & Lab Distribution

| lab       | model                  |   count |   med_words |   mean_words |   pct_short_60w |   em_dash |   spaced_em |   curly_dq |   straight_dq |   curly_sq |   straight_sq |   bold_pct |   bullet_pct |   newlines |
|:----------|:-----------------------|--------:|------------:|-------------:|----------------:|----------:|------------:|-----------:|--------------:|-----------:|--------------:|-----------:|-------------:|-----------:|
| anthropic | claude-fable-5         |     149 |      100.00 |       112.50 |           20.81 |      1.39 |        0.00 |       0.00 |          0.15 |       0.00 |          1.04 |       0.00 |         0.00 |       0.00 |
| anthropic | claude-opus-4-6        |     150 |       98.50 |       115.15 |           20.67 |      1.14 |        0.35 |       0.00 |          0.17 |       0.00 |          0.99 |       0.00 |         0.00 |       0.00 |
| anthropic | claude-opus-4-8        |     150 |      109.00 |       123.59 |           14.67 |      0.87 |        0.00 |       0.00 |          0.13 |       0.00 |          0.91 |       0.00 |         0.00 |       0.00 |
| anthropic | claude-opus-5          |     150 |      116.50 |       123.44 |           17.33 |      1.24 |        0.31 |       0.00 |          0.21 |       0.00 |          1.02 |       0.00 |         0.00 |       0.00 |
| anthropic | claude-sonnet-5        |     150 |       99.50 |       120.05 |           23.33 |      1.25 |        0.00 |       0.00 |          0.24 |       0.00 |          1.52 |       0.00 |         0.00 |       0.00 |
| google    | gemini-3.1-pro-preview |     150 |      104.00 |       119.35 |           19.33 |      0.00 |      nan    |       0.00 |          0.03 |       0.05 |          0.13 |       0.00 |         0.00 |       0.00 |
| google    | gemini-3.6-flash       |     150 |       95.50 |       111.15 |           17.33 |      0.00 |      nan    |       0.00 |          0.06 |       0.21 |          0.26 |       0.00 |         0.00 |       0.00 |
| google    | gemini-3.7-flash       |     150 |      101.50 |       117.11 |           22.00 |      0.01 |        0.00 |       0.00 |          0.00 |       0.36 |          0.18 |       0.00 |         0.00 |       0.00 |
| google    | gemini-3.8-flash       |     150 |       84.00 |       100.68 |           30.00 |      0.00 |      nan    |       0.05 |          0.01 |       0.32 |          0.15 |       0.00 |         0.00 |       0.00 |
| moonshot  | kimi-k3                |     150 |       89.00 |       107.37 |           20.00 |      0.91 |        0.00 |       0.21 |          0.02 |       0.46 |          0.43 |       0.00 |         0.00 |       0.00 |
| openai    | gpt-5.5                |     150 |      103.50 |       110.27 |           21.33 |      0.18 |        0.00 |       0.27 |          0.05 |       0.69 |          0.15 |       0.00 |         0.00 |       0.00 |
| openai    | gpt-5.6-luna           |     150 |      104.50 |       115.39 |           22.00 |      0.50 |        0.00 |       0.23 |          0.00 |       0.72 |          0.02 |       0.00 |         0.00 |       0.00 |
| openai    | gpt-5.6-sol            |     150 |      111.50 |       118.93 |           20.00 |      0.35 |        0.00 |       0.36 |          0.00 |       0.82 |          0.00 |       0.00 |         0.00 |       0.00 |
| openai    | gpt-5.6-terra          |     150 |      100.50 |       113.26 |           16.67 |      0.38 |        0.00 |       0.16 |          0.00 |       0.71 |          0.05 |       0.00 |         0.00 |       0.00 |
| openai    | gpt-6-astra            |     150 |      105.50 |       117.77 |           20.00 |      0.14 |        0.00 |       0.15 |          0.00 |       0.68 |          0.14 |       0.00 |         0.00 |       0.00 |
| qwen      | qwen3.8-max            |     150 |       98.50 |       108.35 |           25.33 |      0.05 |        0.00 |       0.02 |          0.00 |       0.52 |          0.17 |       0.00 |         0.00 |       0.00 |
| zai       | glm-5.3                |     150 |       96.00 |       110.34 |           21.33 |      1.55 |        0.04 |       0.00 |          0.23 |       0.00 |          1.09 |       0.00 |         0.00 |       0.00 |
| zai       | glm-5.3-flash          |     150 |      112.00 |       119.17 |           18.00 |      1.41 |        0.03 |       0.00 |          0.21 |       0.00 |          1.13 |       0.00 |         0.00 |       0.00 |

## 4. Word Length Bucket Distribution (Train vs Test)

| len_bucket   |   train_pct |   train_cnt |   test_pct |   test_cnt |
|:-------------|------------:|------------:|-----------:|-----------:|
| <60w         |       21.53 |      581.00 |      33.33 |       1.00 |
| 60-120w      |       38.38 |     1036.00 |      33.33 |       1.00 |
| 120-200w     |       28.83 |      778.00 |      33.33 |       1.00 |
| >200w        |       11.26 |      304.00 |       0.00 |       0.00 |

## 5. Train vs Test Surface Feature Drift Check

|                      |   train_mean |   test_mean |   train_median |   test_median |
|:---------------------|-------------:|------------:|---------------:|--------------:|
| n_words              |      114.660 |     102.667 |        101.000 |       111.000 |
| avg_word_len         |        5.658 |       5.933 |          5.613 |         5.856 |
| avg_sent_words       |       23.934 |      22.495 |         22.700 |        22.200 |
| ttr                  |        0.824 |       0.815 |          0.823 |         0.820 |
| em_dash_per_100w     |        0.632 |       0.000 |          0.000 |         0.000 |
| curly_dq_per_100w    |        0.080 |       0.000 |          0.000 |         0.000 |
| straight_dq_per_100w |        0.084 |       0.000 |          0.000 |         0.000 |
| curly_sq_per_100w    |        0.308 |       0.601 |          0.000 |         0.000 |
| straight_sq_per_100w |        0.521 |       0.000 |          0.000 |         0.000 |
| newlines_per_100w    |        0.000 |       0.000 |          0.000 |         0.000 |
| has_bold_md          |        0.000 |       0.000 |          0.000 |         0.000 |
| has_bullets          |        0.000 |       0.000 |          0.000 |         0.000 |
