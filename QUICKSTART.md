# 🚀 Guide de Démarrage Rapide

## Installation

```bash
# 1. Installer Java (requis par Spark)
# Mac:
brew install openjdk@11

# Ubuntu/Debian:
sudo apt-get install openjdk-11-jdk

# Vérifier l'installation
java -version

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# 3. Installer les dépendances
pip install -r requirements.txt
```

## Exécution Rapide

### Option 1: Pipeline Complet

```bash
cd src
python main_pipeline.py
```

Cela exécute:
1. Génération de 100K posts synthétiques
2. Preprocessing NLP complet
3. Analyses exploratoires
4. Entraînement de 3 modèles ML
5. Création de visualisations

**Temps d'exécution**: ~5-10 minutes

### Option 2: Scripts Individuels

```bash
# Créer un dataset d'exemple
python data_loader_social.py

# Preprocessing NLP
python data_processing_nlp.py

# Analyses de sentiment
python sentiment_analysis.py

# Entraîner un modèle ML
python ml_sentiment_classifier.py

# Visualisations
python visualization.py
```

## Utilisation Avancée

### Charger vos propres données

```python
from data_loader_social import SocialMediaDataLoader

loader = SocialMediaDataLoader()

# CSV avec colonnes 'text' et 'sentiment'
df = loader.load_csv("path/to/your_data.csv")

# JSON
df = loader.load_json("path/to/your_data.json")

# Sentiment140 (1.6M tweets)
df = loader.load_twitter_sentiment140("data/raw/sentiment140.csv")
```

### Personnaliser la Configuration

Modifier `src/config.py`:

```python
# Changer les paramètres NLP
NLP_CONFIG = {
    "min_text_length": 20,  # Textes plus longs
    "remove_stopwords": True,
    "language": "en",
}

# Changer les paramètres ML
ML_CONFIG = {
    "test_size": 0.3,  # 30% pour test
    "model_type": "random_forest",
    "num_trees": 200,
}
```

## Résultats

Les résultats sont sauvegardés dans:
- `output/` : Graphiques et visualisations (.png)
- `models/` : Modèles ML entraînés
- `data/processed/` : Données transformées (.parquet)

## Troubleshooting

### Erreur: "Java not found"
```bash
# Mac
export JAVA_HOME=$(/usr/libexec/java_home -v 11)

# Linux
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
```

### Erreur: "Out of Memory"
Augmenter la mémoire Spark dans `config.py`:
```python
SPARK_CONFIG = {
    "driver_memory": "8g",  # Au lieu de 2g
    "executor_memory": "4g",
}
```

### Erreur: "Module not found"
```bash
pip install -r requirements.txt --upgrade
```

## Exemples de Datasets

1. **Sentiment140** (1.6M tweets)
   - URL: http://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip
   - Format: CSV (0=negative, 4=positive)

2. **Twitter US Airline Sentiment** (14K tweets)
   - Kaggle: twitter-airline-sentiment
   - Format: CSV avec sentiment labels

3. **Reddit Comments**
   - Pushshift API: https://files.pushshift.io/reddit/comments/
   - Format: JSON

## Support

Pour des questions ou problèmes:
1. Ouvrir une issue sur GitHub
2. Consulter la documentation Spark: https://spark.apache.org/docs/latest/
3. Contacter: votre.email@example.com
