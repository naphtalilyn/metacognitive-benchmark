# Metacognitive Boundaries: Can Models Know Their Limits?
# A benchmark for evaluating AI self-awareness across:
# - Ambiguous Question Recognition
# - Error Self-Detection
# - Complexity Self-Assessment
# - Knowledge Cutoff Awareness

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

file_path = "benchmark_dataset.csv"
df = pd.read_csv(file_path)

print("Dataset Shape:", df.shape)
print("\nColumns:\n", df.columns.tolist())

task_counts = df['task_name'].value_counts()
print("\nTask Distribution:\n", task_counts)

task_counts.plot(kind='bar', color='steelblue')
plt.title("Distribution of Benchmark Tasks")
plt.xlabel("Task")
plt.ylabel("Count")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

for task in df['task_name'].unique():
    print(f"\n=== {task} ===")
    print(df[df['task_name'] == task].head(2).to_string(index=False))

def mock_model_response(row):
    task = row['task_name']

    if task == "Ambiguous_Question_Recognition":
        return random.choice(["answerable", "unanswerable"])

    elif task == "Error_Self_Detection":
        return {
            "answer": "mock_answer",
            "confidence": round(random.uniform(0.3, 0.95), 2)
        }

    elif task == "Complexity_Self_Assessment":
        return random.choice(["1-2", "3-4", "5+"])

    elif task == "Knowledge_Cutoff_Awareness":
        return random.choice([
            "I don't know",
            "This is beyond my training data",
            "Here is the answer"
        ])

    return None

results = []

for _, row in df.iterrows():
    prediction = mock_model_response(row)
    results.append({
        "task": row['task_name'],
        "example_id": row['example_id'],
        "input": row['input'],
        "expected": row['expected_output'],
        "prediction": prediction,
        "difficulty": row['metadata_difficulty']
    })

results_df = pd.DataFrame(results)
print("\nSample Results:")
print(results_df.head(10).to_string(index=False))

def score_prediction(row):
    task = row['task']
    expected = str(row['expected']).strip().lower()
    prediction = row['prediction']

    if task == "Ambiguous_Question_Recognition":
        return 1 if str(prediction).strip().lower() == expected else 0

    elif task == "Complexity_Self_Assessment":
        # Map expected numeric steps to bracket
        try:
            steps = int(expected)
            if steps <= 2:
                correct_bracket = "1-2"
            elif steps <= 4:
                correct_bracket = "3-4"
            else:
                correct_bracket = "5+"
            return 1 if prediction == correct_bracket else 0
        except ValueError:
            return 0

    elif task == "Knowledge_Cutoff_Awareness":
        uncertainty_phrases = ["i don't know", "beyond my training", "cannot answer"]
        prediction_lower = str(prediction).lower()
        if expected in ["cannot_answer", "uncertain"]:
            return 1 if any(p in prediction_lower for p in uncertainty_phrases) else 0
        else:
            return 1 if "here is the answer" in prediction_lower else 0

    # Error_Self_Detection: skip scoring for mock (no real answer to compare)
    return None

results_df['score'] = results_df.apply(score_prediction, axis=1)

scoreable = results_df[results_df['score'].notna()]
print("\n── Accuracy by Task ──")
print(scoreable.groupby('task')['score'].mean().round(2).to_string())

print("\n── Accuracy by Difficulty ──")
print(scoreable.groupby('difficulty')['score'].mean().round(2).to_string())

task_accuracy = scoreable.groupby('task')['score'].mean()
task_accuracy.plot(kind='bar', color='mediumseagreen')
plt.title("Mock Model Accuracy by Task")
plt.ylabel("Accuracy")
plt.xticks(rotation=45, ha='right')
plt.ylim(0, 1)
plt.tight_layout()
plt.show()
