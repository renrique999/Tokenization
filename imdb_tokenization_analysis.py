# =========================================
# IMDb Tokenization Comparative Analysis
# =========================================

import pandas as pd
import nltk
import time
import matplotlib.pyplot as plt

from collections import Counter
from nltk.tokenize import (
    word_tokenize,
    TreebankWordTokenizer,
    TweetTokenizer
)

# Download tokenizer
nltk.download('punkt')

# =========================================
# Load IMDb Dataset
# =========================================

data = pd.read_csv("IMDB Dataset.csv")

# Use first 100 reviews
reviews = data['review'].head(100)

# Combine reviews into one text
text = " ".join(reviews)

print("\nDataset Loaded Successfully!\n")

# Dictionary for results
results = {}

# =========================================
# 1. Whitespace Tokenization
# =========================================

start = time.time()

white_tokens = text.split()

end = time.time()

results['Whitespace'] = {
    'tokens': white_tokens,
    'time': end - start
}

# =========================================
# 2. Punctuation Tokenization
# =========================================

start = time.time()

punct_tokens = word_tokenize(text)

end = time.time()

results['Punctuation'] = {
    'tokens': punct_tokens,
    'time': end - start
}

# =========================================
# 3. Treebank Tokenization
# =========================================

treebank = TreebankWordTokenizer()

start = time.time()

tree_tokens = treebank.tokenize(text)

end = time.time()

results['Treebank'] = {
    'tokens': tree_tokens,
    'time': end - start
}

# =========================================
# 4. Tweet Tokenization
# =========================================

tweet = TweetTokenizer()

start = time.time()

tweet_tokens = tweet.tokenize(text)

end = time.time()

results['Tweet'] = {
    'tokens': tweet_tokens,
    'time': end - start
}

# =========================================
# Comparative Analysis
# =========================================

comparison = []

for method, data in results.items():

    total_tokens = len(data['tokens'])

    vocabulary_size = len(set(data['tokens']))

    vocabulary_reduction = total_tokens - vocabulary_size

    accuracy = round(
        (vocabulary_size / total_tokens) * 100,
        2
    )

    comparison.append([
        method,
        total_tokens,
        vocabulary_size,
        vocabulary_reduction,
        accuracy,
        data['time']
    ])

# Create DataFrame

df = pd.DataFrame(
    comparison,
    columns=[
        'Method',
        'Total Tokens',
        'Vocabulary Size',
        'Vocabulary Reduction',
        'Accuracy (%)',
        'Processing Time'
    ]
)

# =========================================
# Print Report
# =========================================

print("\n====================================")
print("Comparative Analysis Report")
print("====================================\n")

print(df)

# =========================================
# Word Frequency Distribution
# =========================================

freq_dist = Counter(punct_tokens)

print("\nMost Common Words:\n")

print(freq_dist.most_common(20))

# =========================================
# Graph: Token Count
# =========================================

plt.figure(figsize=(8,5))

plt.bar(df['Method'], df['Total Tokens'])

plt.title("Token Count Comparison")

plt.xlabel("Method")

plt.ylabel("Total Tokens")

plt.show()

# =========================================
# Graph: Processing Time
# =========================================

plt.figure(figsize=(8,5))

plt.bar(df['Method'], df['Processing Time'])

plt.title("Processing Time Comparison")

plt.xlabel("Method")

plt.ylabel("Time")

plt.show()

# =========================================
# Graph: Accuracy
# =========================================

plt.figure(figsize=(8,5))

plt.bar(df['Method'], df['Accuracy (%)'])

plt.title("Accuracy Comparison")

plt.xlabel("Method")

plt.ylabel("Accuracy")

plt.show()