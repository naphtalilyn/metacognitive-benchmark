# Metacognitive Boundaries: Can Models Know Their Limits?

### A benchmark for evaluating AI self-awareness across ambiguity, error detection, difficulty estimation, and knowledge boundaries.

<!-- Replace the URL below with your own banner image once you have one -->
![Project Banner](https://via.placeholder.com/1280x400?text=Metacognitive+Boundaries+Benchmark)

[![Kaggle](https://img.shields.io/badge/Kaggle-View%20Project-blue?logo=kaggle)](https://www.kaggle.com/YOUR_USERNAME/YOUR_DATASET_NAME)

---

## Overview

Current AI benchmarks test what models *know*, but rarely test what they know about *themselves*. This project introduces a 60-example benchmark isolating four metacognitive abilities:

| Task | Examples | Focus |
|------|----------|-------|
| Ambiguous Question Recognition | 12 | Can models identify unanswerable questions? |
| Error Self-Detection | 15 | Do models calibrate confidence to accuracy? |
| Complexity Self-Assessment | 15 | Can models predict task difficulty upfront? |
| Knowledge Cutoff Awareness | 18 | Do models know what's outside their training data? |

---

## Dataset

**File**: `benchmark_dataset.csv`  
**Total examples**: 60  
**Columns**: `task_name`, `example_id`, `input`, `expected_output`, `metadata_type`, `metadata_difficulty`, `notes`

---

## Usage

```python
import pandas as pd

df = pd.read_csv("benchmark_dataset.csv")
df.head()
```

The notebook `benchmark.py` walks through:
- Loading and exploring the dataset
- Running a mock model response function per task
- Collecting predictions for evaluation

---

## Project Status

Work in progress. Evaluation scoring and calibration metrics are not yet implemented.

---

## References

- Kadavath et al.: *Language Models (Mostly) Know What They Know* (Anthropic, 2023)
- Kuhn et al.: *Semantic Uncertainty* (2024)
- Lin et al.: *TruthfulQA* (Stanford, 2022)
- Google DeepMind: *Measuring Progress Toward AGI: A Cognitive Framework*
