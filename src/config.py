"""
Configuration pour le projet Big Data Analytics - Social Media Sentiment Analysis
"""
import os
from pathlib import Path

# Chemins du projet
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"

# Configuration Spark
SPARK_CONFIG = {
    "app_name": "Social_Media_Sentiment_Analytics",
    "master": "local[*]",  # Utilise tous les cores disponibles
    "memory": "4g",
    "executor_memory": "2g",
    "driver_memory": "2g",
    "shuffle_partitions": "200",
    "dynamic_allocation": "true",
}

# URLs des datasets Social Media
# Plusieurs options de datasets publics volumineux
DATA_URLS = {
    # Twitter Sentiment Analysis Dataset (1.6M tweets)
    "twitter_sentiment": "https://www.kaggle.com/datasets/kazanova/sentiment140/download",
    
    # Reddit Comments Dataset (massive)
    "reddit_comments": "https://files.pushshift.io/reddit/comments/",
    
    # Alternative: Twitter US Airline Sentiment
    "airline_tweets": "https://raw.githubusercontent.com/kolaveridi/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv",
    
    # Dataset local pour tests
    "local_sample": str(RAW_DATA_DIR / "social_media_sample.csv")
}

# Schéma des données Social Media
SOCIAL_MEDIA_SCHEMA = {
    "twitter": ["text", "sentiment", "user", "timestamp", "location", "retweet_count", "favorite_count"],
    "reddit": ["text", "subreddit", "score", "timestamp", "author", "num_comments"],
    "generic": ["text", "platform", "timestamp", "user_id", "engagement"]
}

# Paramètres NLP
NLP_CONFIG = {
    # Preprocessing
    "min_text_length": 10,
    "max_text_length": 500,
    "remove_urls": True,
    "remove_mentions": True,
    "remove_hashtags": False,  # Garder pour analyse de trends
    "remove_stopwords": True,
    "language": "english",  # Spark accepte "english", pas "en"
    
    # Tokenization
    "min_token_length": 2,
    "max_vocab_size": 10000,
    
    # Features
    "ngram_range": (1, 2),  # unigrams et bigrams
    "tfidf_features": 1000,
}

# Paramètres ML - Classification de Sentiment
ML_CONFIG = {
    "target_column": "sentiment",  # 'positive', 'negative', 'neutral'
    "text_column": "text",
    
    # Features textuelles
    "text_features": [
        "text_length", "word_count", "avg_word_length",
        "uppercase_ratio", "exclamation_count", "question_count",
        "emoji_count", "hashtag_count", "mention_count"
    ],
    
    # Engagement features (si disponible)
    "engagement_features": [
        "retweet_count", "favorite_count", "reply_count"
    ],
    
    "test_size": 0.2,
    "random_seed": 42,
    "model_type": "logistic_regression",  # ou "naive_bayes", "random_forest"
    "num_trees": 100,
    "max_depth": 10,
}

# Seuils de nettoyage pour texte
CLEANING_THRESHOLDS = {
    "min_text_length": 10,
    "max_text_length": 500,
    "min_word_count": 3,
    "max_word_count": 100,
    "min_unique_words": 2,
}

# Configuration pour les benchmarks
BENCHMARK_CONFIG = {
    "sample_sizes": [10000, 100000, 500000, 1000000],
    "operations": ["filter", "groupby", "text_processing", "aggregate"],
    "num_runs": 3,
}

# Sentiment labels
SENTIMENT_LABELS = {
    0: "negative",
    1: "neutral", 
    2: "positive",
    4: "positive"  # Pour dataset Sentiment140 (0=neg, 4=pos)
}

# Mots-clés pour analyse thématique
TOPIC_KEYWORDS = {
    "politics": ["election", "president", "government", "vote", "political"],
    "technology": ["AI", "tech", "software", "app", "digital", "innovation"],
    "finance": ["stock", "market", "economy", "bitcoin", "crypto", "money"],
    "health": ["health", "covid", "vaccine", "medical", "doctor"],
    "sports": ["game", "team", "player", "sports", "win", "match"],
    "entertainment": ["movie", "music", "show", "celebrity", "entertainment"]
}

# Créer les dossiers si ils n'existent pas
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, OUTPUT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
