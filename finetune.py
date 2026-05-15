import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import numpy as np
import evaluate

# ==========================================
# STEP 1: Load CSV Dataset
# ==========================================
print("Loading dataset...")

df = pd.read_csv("IMDB Dataset.csv")

# Convert sentiment text to numbers
df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

# Use small sample for faster training
df = df.sample(200, random_state=42)

# Split dataset
train_df = df.iloc[:160]
eval_df = df.iloc[160:]

# Convert pandas dataframe to HuggingFace dataset
train_dataset = Dataset.from_pandas(train_df)
eval_dataset = Dataset.from_pandas(eval_df)

# ==========================================
# STEP 2: Load Tokenizer
# ==========================================
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

# ==========================================
# STEP 3: Tokenization
# ==========================================
print("Tokenizing data...")

def tokenize_function(examples):
    return tokenizer(
        examples["review"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True
)

tokenized_eval = eval_dataset.map(
    tokenize_function,
    batched=True
)

# Rename label column
tokenized_train = tokenized_train.rename_column(
    "sentiment",
    "labels"
)

tokenized_eval = tokenized_eval.rename_column(
    "sentiment",
    "labels"
)

# ==========================================
# STEP 4: Load Model
# ==========================================
print("Loading model...")

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# ==========================================
# STEP 5: Metrics
# ==========================================
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return metric.compute(
        predictions=predictions,
        references=labels
    )

# ==========================================
# STEP 6: Training Arguments
# ==========================================
print("Setting up training...")

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=10
)

# ==========================================
# STEP 7: Trainer
# ==========================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    compute_metrics=compute_metrics,
)

# ==========================================
# STEP 8: Train Model
# ==========================================
print("Starting training...")

trainer.train()

# ==========================================
# STEP 9: Save Model
# ==========================================
print("Saving model...")

trainer.save_model("./my_finetuned_imdb_model")

tokenizer.save_pretrained(
    "./my_finetuned_imdb_model"
)

print("Fine-tuning completed!")