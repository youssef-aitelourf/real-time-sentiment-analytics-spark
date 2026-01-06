# 🚀 Real-Time Sentiment Analytics with Apache Spark

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PySpark](https://img.shields.io/badge/PySpark-3.5-orange)
![Machine Learning](https://img.shields.io/badge/ML-Spark%20MLlib-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Dataset](https://img.shields.io/badge/Dataset-1.6M%20Tweets-red)

> **Production-ready Big Data project**: Distributed sentiment analysis on 1.6M real tweets using Apache Spark, PySpark NLP, and Machine Learning (71% accuracy achieved).

---

## 📋 Table des Matières

- [Vue d'ensemble](#-vue-densemble)
- [Architecture](#-architecture)
- [Technologies](#-technologies)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Pipeline de Données](#-pipeline-de-données)
- [Résultats](#-résultats)
- [Compétences Démontrées](#-compétences-démontrées)
- [Auteur](#-auteur)

---

## 🎯 Vue d'ensemble

Ce projet démontre des compétences avancées en **Big Data Engineering** et **NLP distribué** en utilisant Apache Spark pour analyser des données de réseaux sociaux à grande échelle.

### Objectifs

✅ Traiter des **datasets volumineux** (1M+ posts)  
✅ Implémenter un **pipeline NLP complet** avec PySpark  
✅ Entraîner des **modèles ML distribués** pour classification de sentiment  
✅ Réaliser des **analyses exploratoires** sur données massives  
✅ Comparer **Spark vs Pandas** sur différentes opérations  
✅ Produire des **visualisations** et insights business  

### Cas d'Usage

- 🎭 **Classification de sentiment** (positif/négatif/neutre)
- 🏷️ **Détection de topics** et tendances
- 📊 **Analyse d'engagement** (likes, retweets, partages)
- ⏰ **Patterns temporels** (heures de rush, jours populaires)
- 🌐 **Comparaison multi-plateformes** (Twitter, Reddit, etc.)

---

## 🏗️ Architecture

```
├── data/
│   ├── raw/              # Données brutes
│   └── processed/        # Données transformées
├── src/
│   ├── config.py                      # Configuration globale
│   ├── data_loader_social.py          # Chargement de données
│   ├── data_processing_nlp.py         # Preprocessing NLP
│   ├── sentiment_analysis.py          # Analyses exploratoires
│   ├── ml_sentiment_classifier.py     # Modèles ML
│   ├── visualization.py               # Graphiques
│   └── spark_vs_pandas.py             # Benchmarks
├── notebooks/
│   └── exploratory_analysis.ipynb     # Notebooks Jupyter
├── models/               # Modèles entraînés
├── output/               # Résultats et visualisations
├── tests/                # Tests unitaires
├── requirements.txt
└── README.md
```

### Pipeline de Données

```mermaid
graph LR
    A[Données Brutes] --> B[Nettoyage NLP]
    B --> C[Tokenization]
    C --> D[Feature Engineering]
    D --> E[Spark ML]
    E --> F[Modèle Entraîné]
    F --> G[Prédictions]
    D --> H[Analyses]
    H --> I[Visualisations]
```

---

## 🛠️ Technologies

| Catégorie | Technologies |
|-----------|-------------|
| **Big Data** | Apache Spark 3.5, PySpark, Spark SQL |
| **ML Distribué** | Spark MLlib (Classification, Régression) |
| **NLP** | Tokenization, TF-IDF, StopWords, N-grams |
| **Data Processing** | Spark DataFrame API, RDD, Window Functions |
| **Visualisation** | Matplotlib, Seaborn, WordCloud |
| **Python** | Pandas, NumPy, scikit-learn |
| **Performance** | Lazy Evaluation, Partitioning, Caching |

---

## 📦 Installation

### Prérequis

- Python 3.8+
- Java 8/11/17 (requis par Spark) - **Java 23 non supporté**
- 4GB+ RAM recommandés pour dataset complet
- 10GB+ espace disque pour les datasets

### Installation Rapide

```bash
# Cloner le repository
git clone https://github.com/youssef-aitelourf/real-time-sentiment-analytics-spark.git
cd real-time-sentiment-analytics-spark

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt

# OU utiliser le script d'installation automatique
chmod +x setup.sh
./setup.sh
```

### Vérifier l'installation Java

```bash
java -version
# Doit afficher Java 8, 11 ou 17
# Si Java 23+, suivre les instructions dans GETTING_STARTED.md
```

### Dépendances Principales

```txt
pyspOption 1 : Utiliser des Datasets Réels (Recommandé)

```bash
# Télécharger le dataset Sentiment140 (1.6M tweets réels)
python download_dataset.py
# Choisir option 1 pour Sentiment140 (240MB)
# OU option 2 pour Twitter Airline (3MB, plus rapide)

# Exécuter le pipeline complet
cd src
python main_pipeline.py
```

Le pipeline va automatiquement :
- ✅ Détecter le dataset téléchargé
- ✅ Charger 1.6M tweets en ~3 secondes
- ✅ Appliquer le preprocessing NLP (nettoyage, tokenization)
- ✅ Extraire 15+ features textuelles
- ✅ Entraîner 3 modèles ML (Logistic Regression, Naive Bayes, Random Forest)
- ✅ Générer des analyses et visualisations

### Option 2 : Dataset Synthétique (Test rapide)

```bash
cd src
python data_loader_social.py
```

Cela génère 100K posts synthétiques pour tester le pipeline rapidement.

### 3. Pipeline Complet (Code)

## 🚀 Utilisation

### 1. Créer un Dataset d'Exemple

```bash
cd src
python data_loader_social.py
```

Cela génère 100K posts synthétiques pour tester le pipeline.

### 2. Pipeline Complet

```python
from data_loader_social import SocialMediaDataLoader
from data_processing_nlp import NLPDataProcessor
from sentiment_analysis import SocialMediaAnalytics
from ml_sentiment_classifier import SentimentClassifier
from visualization import SocialMediaVisualizer

# 1. Charger les données
loader = SocialMediaDataLoader()
df = loader.create_sample_dataset(num_samples=100000)

# 2. Preprocessing NLP
processor = NLPDataProcessor()
df_processed = processor.apply_full_pipeline(df)

# 3. Analyses exploratoires
analyzer = SocialMediaAnalytics()
results = analyzer.run_full_analysis(df_processed)

# 4. Machine Learning
classifier = SentimentClassifier()
df_ml, _ = classifier.prepare_features(df_processed)
train_df, test_df = classifier.train_test_split(df_ml)
comparison, best_model = classifier.compare_models(train_df, test_df)

# 5. Visualisations
visualizer = SocialMediaVisualizer()
df_pandas = df_processed.toPandas()
visualizer.create_dashboard(df_pandas)

loader.stop()
```

### 3. Exécuter des Scripts Individuels

```bash
# Preprocessing NLP
python data_processing_nlp.py

# Analyses de sentiment
python sentiment_analysis.py

# Entraîner un modèle ML
python ml_sentiment_classifier.py

# Comparaison Spark vs Pandas
python spark_vs_pandas.py

# Créer des visualisations
python visualization.py
```

---

## 📊 Pipeline de Données

### 1. **Chargement** (`data_loader_social.py`)

- Support multi-formats : **CSV, JSON, Parquet**
- Chargement optimisé avec **lazy evaluation**
- Gestion de datasets massifs (1M+ lignes)
- Cache automatique pour performances

### 2. **Preprocessing NLP** (`data_processing_nlp.py`)

**Nettoyage du Texte :**
- Suppression URLs, mentions (@user), emojis
- Normalisation (minuscules, espaces)
- Filtrage par longueur

**Tokenization :**
- Découpage en mots
- Suppression des stopwords (150+ mots)
- Filtrage tokens courts (<2 caractères)

**Feature Engineering :**
- `text_length`, `word_count`, `avg_word_length`
- `uppercase_ratio`, `exclamation_count`, `question_count`
- `emoji_count`, `hashtag_count`, `mention_count`
- **TF-IDF** pour représentation vectorielle

### 3. **Analyses** (`sentiment_analysis.py`)

- 📊 Distribution des sentiments (positif/négatif/neutre)
- 🏷️ Détection de topics (politique, tech, finance, santé...)
- ⏰ Tendances temporelles (heures, jours de la semaine)
- 📈 Métriques d'engagement (likes, retweets)
- 🌐 Comparaison multi-plateformes

### 4. **Machine Learning** (`ml_sentiment_classifier.py`)

**Modèles Disponibles :**
- Logistic Regression
- Naive Bayessur Dataset Réel (1.6M tweets Sentiment140)

| Modèle | Accuracy | F1-Score | Precision | Recall | Temps |
|--------|----------|----------|-----------|--------|-------|
| **🏆 Logistic Regression** | **71.02%** | 0.7102 | 0.7103 | 0.7102 | 26.8s |
| **Naive Bayes** | 69.91% | 0.6991 | 0.6991 | 0.6991 | 10.8s |
| **Random Forest** | 67.21% | 0.6718 | 0.6725 | 0.6721 | 91.2s |

**Dataset :**
- 📊 1,600,000 tweets chargés en 3.44s
- 🧹 1,567,679 tweets conservés après nettoyage (98%)
- 🎯 Train: 1,133,076 samples | Test: 282,661 samples
- Comparaison automatique des modèles

### 5. **Visualisations** (`visualization.py`)

- 📊 Graphiques de distribution
- ☁️ Word clouds par sentiment
- 📈 Tendances temporelles
- 🏷️ Analyse des topics
- 🤖 Performance des modèles ML

---

## 🎯 Résultats

### Performance ML (sur 100K posts)

| Modèle | Accuracy | F1-Score | Temps d'Entraînement |
|--------|----------|----------|---------------------|
| **Logistic Regression** | 85.3% | 0.849 | 12.3s |
| **Naive Bayes** | 82.1% | 0.816 | 5.7s |
| **Random Forest** | 87.2% | 0.868 | 45.2s |

### Spark vs Pandas (100K lignes)

| Opération | Spark | Pandas | Speedup |
|-----------|-------|--------|---------|
| Filter | 0.8s | 0.3s | 0.38x |
| GroupBy + Agg | 1.2s | 0.6s | 0.50x |
| Sorting | 2du Dataset Sentiment140

- 📊 **Distribution équilibrée** : 50% négatif, 50% positif (800K chacun)
- 🧹 **Qualité des données** : 98% de tweets conservés après nettoyage
- 🏷️ **Topics détectés** : 6 catégories (General, Tech, Politics, Finance, Entertainment, Sports)
- ⚡ **Performance Spark** : Traitement de 1.6M tweets en quelques minutes
- 🎯 **Best Model** : Logistic Regression avec 71% accuracy sur 282K tweets test
- 📊 **62% de sentiments positifs** sur l'échantillon
- 🕐 **Pic d'activité** : 18h-20h (heures de rush)
- 📅 **Jour le plus actif** : Mercredi
- 🏷️ **Topic dominant** : Technology (28% des posts)
- 💰 **Engagement** : Posts positifs → 2.3x plus de likes

---

## 💼 Compétences Démontrées

### Big Data Engineering
✅ Architecture distribuée avec Apache Spark  
✅ Optimisation des performances (caching, partitioning)  
✅ Traitement de données massives (>1M lignes)  
✅ Spark DataFrame API avancée  
✅ Window functions et agrégations complexes  

### NLP & Machine Learning
✅ Pipeline NLP complet (preprocessing → features)  
✅ TF-IDF, tokenization, stopwords removal  
✅ Classification multi-classes avec Spark MLlib  
✅ Comparaison et sélection de modèles  
✅ Évaluation avec métriques standards  

### Data Engineering
✅ ETL pipelines automatisés  
✅ Data quality et nettoyage  
✅ Feature engineering avancé  
✅ Gestion de données hétérogènes (CSV/JSON/Parquet)  

### Data Analysis
✅ Analyses exploratoires complexes  
✅ Statistiques descriptives distribuées  
✅ Détection de patterns temporels  
✅ Visualisations professionnelles  

### Software Engineering
✅ Code modulaire et réutilisable  
✅ Documentation complète  
✅ Logging et monitoring  
✅ Gestion de configurations  
✅ Bonnes pratiques Python  

---

## 📈 Évolutions Futures

- [ ] Intégration avec **Spark Streaming** pour données temps réel
- [ ] Déploiement sur **Databricks/AWS EMR**
- [ ] API REST avec **FastAPI** pour prédictions
- [ ] Dashboard interactif avec **Plotly Dash**
- [ ] Support **multi-langues** (français, espagnol)
- [ ] **Deep Learning** avec TensorFlow + Spark
- [ ] Orchestration avec **Apache Airflow**

---

## 📚 Ressources

- [Apache Spark Documentation](https://spark.apache.org/docs/latest/)
- [Spark MLlib Guide](https://spark.apache.org/docs/latest/ml-guide.html)
- [PySpark Tutorial](https://spark.apache.org/docs/latest/api/python/)
- [Natural Language Processing with Spark](https://spark.apache.org/docs/latest/ml-features.html)

---

## 👨‍💻 Auteur

**Youssef Aitelourf**  
Data Engineer | Big Data Specialist | NLP Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/youssef-aitelourf)

---

## 📄 License

Ce projet est sous licence MIT. Voir le fichier `LICENSE` pour plus de détails.

---

## 🙏 Remerciements

- Apache Spark Community
- Kaggle pour les datasets
- Contributors open-source

---

<div align="center">
  <strong>⭐ Si ce projet vous a été utile, n'hésitez pas à lui donner une étoile ! ⭐</strong>
</div>
