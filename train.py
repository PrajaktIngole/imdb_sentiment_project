from transformers import pipeline
import pandas as pd

# Load dataset
df = pd.read_csv("IMDB Dataset.csv")

# Take only first 10 reviews for testing
sample_reviews = df["review"].head(10)

# Load pretrained sentiment model
classifier = pipeline("sentiment-analysis")

# Predict sentiment
for review in sample_reviews:
    result = classifier(review[:512])  # limit text length
    print(result)