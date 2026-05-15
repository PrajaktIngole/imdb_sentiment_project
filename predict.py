from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="./my_finetuned_imdb_model"
)

text = "This movie was absolutely fantastic!"

result = classifier(text)

print(result)