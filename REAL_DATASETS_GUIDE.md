# 📊 Guide d'Utilisation de Vrais Datasets

## 🚀 Téléchargement Automatique (RECOMMANDÉ)

### Étape 1 : Lancer le script de téléchargement

```bash
cd "/Users/youssefaitelourf/Desktop/Projets Perso/Big Data Spark Project"
python download_dataset.py
```

### Étape 2 : Choisir votre dataset

```
1. Sentiment140 (1.6M tweets) ⭐ RECOMMANDÉ
   - 1,600,000 tweets réels
   - ~240 MB
   - Téléchargement: 2-5 minutes

2. Twitter US Airline (14K tweets)
   - 14,640 tweets
   - ~3 MB
   - Téléchargement: 10 secondes
```

### Étape 3 : Le pipeline utilisera automatiquement le dataset

```bash
cd src
python main_pipeline.py
```

✅ Le code détecte automatiquement si un vrai dataset existe et l'utilise !

---

## 📥 Datasets Disponibles

### 1. **Sentiment140** ⭐ RECOMMANDÉ

**Description** :
- 1,600,000 tweets extraits avec l'API Twitter
- Période : avril-juin 2009
- Sentiments : 0 (négatif), 4 (positif)
- Format : CSV (6 colonnes)

**Colonnes** :
```
0: sentiment (0=négatif, 4=positif)
1: ids (ID du tweet)
2: date (date du tweet)
3: flag (query flag)
4: user (nom d'utilisateur)
5: text (contenu du tweet)
```

**Source** : Stanford University  
**Téléchargement** : Via `download_dataset.py`

**Utilisation dans le code** :
```python
# Automatique si fichier présent dans data/raw/sentiment140.csv
# OU manuellement :
df = loader.load_twitter_sentiment140("data/raw/sentiment140.csv")
```

---

### 2. **Twitter US Airline Sentiment**

**Description** :
- 14,640 tweets sur des compagnies aériennes américaines
- Février 2015
- Sentiments : negative, neutral, positive
- Problèmes identifiés (retards, bagages, etc.)

**Colonnes principales** :
- `airline_sentiment` : sentiment (negative/neutral/positive)
- `text` : contenu du tweet
- `airline` : compagnie aérienne
- `name` : nom de l'utilisateur
- `retweet_count` : nombre de retweets

**Source** : Kaggle  
**Téléchargement** : Via `download_dataset.py`

**Utilisation** :
```python
df = loader.load_csv("data/raw/twitter_airline.csv", 
                     text_col="text",
                     label_col="airline_sentiment")
```

---

## 🔧 Téléchargement Manuel

Si le script automatique échoue :

### Sentiment140

1. Aller sur : http://help.sentiment140.com/for-students
2. Cliquer sur "training.1600000.processed.noemoticon.csv.zip"
3. Télécharger et décompresser
4. Placer le fichier CSV dans : `data/raw/sentiment140.csv`

### Twitter Airline

1. Aller sur : https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
2. Télécharger "Tweets.csv"
3. Placer dans : `data/raw/twitter_airline.csv`

---

## 🎯 Autres Datasets Compatibles

Le projet peut charger N'IMPORTE QUEL CSV/JSON avec :
- Une colonne **texte** (tweets, reviews, posts)
- Une colonne **label** (sentiment, catégorie, etc.)

### Exemples de datasets alternatifs :

#### IMDB Movie Reviews (50K)
- **URL** : https://ai.stanford.edu/~amaas/data/sentiment/
- **Format** : Fichiers texte
- **Sentiments** : positif / négatif

#### Amazon Product Reviews (millions)
- **URL** : https://nijianmo.github.io/amazon/index.html
- **Format** : JSON
- **Sentiments** : 1-5 étoiles

#### Yelp Reviews (millions)
- **URL** : https://www.yelp.com/dataset
- **Format** : JSON
- **Sentiments** : 1-5 étoiles

---

## 🔄 Comment Changer de Dataset

### Option 1 : Détection Automatique (Actuel)

Le `main_pipeline.py` détecte automatiquement :
1. `data/raw/sentiment140.csv` → Utilise Sentiment140
2. `data/raw/twitter_airline.csv` → Utilise Twitter Airline
3. Sinon → Dataset synthétique

### Option 2 : Forcer un Dataset Spécifique

Éditer `src/main_pipeline.py` ligne 30 :

```python
# Pour Sentiment140
df = loader.load_twitter_sentiment140("data/raw/sentiment140.csv")

# Pour Twitter Airline
df = loader.load_csv("data/raw/twitter_airline.csv",
                     text_col="text",
                     label_col="airline_sentiment")

# Pour votre propre CSV
df = loader.load_csv("data/raw/votre_fichier.csv",
                     text_col="texte",        # nom de votre colonne texte
                     label_col="categorie")   # nom de votre colonne label
```

---

## 📊 Performances Attendues

| Dataset | Lignes | Temps Chargement | Temps Preprocessing | Temps ML Total |
|---------|--------|------------------|---------------------|----------------|
| Synthétique (100K) | 100,000 | 10s | 2 min | 5 min |
| Twitter Airline | 14,640 | 5s | 30s | 2 min |
| Sentiment140 | 1,600,000 | 1 min | 15 min | 30-45 min |

**Note** : Pour Sentiment140 complet, vous pouvez :
- Utiliser un échantillon : `df.limit(100000)` dans le code
- Augmenter la mémoire Spark dans `config.py`

---

## 🐛 Résolution de Problèmes

### Erreur : "File not found"
```bash
# Vérifier que le fichier existe
ls -lh data/raw/

# Re-télécharger
python download_dataset.py
```

### Erreur : "Out of Memory" avec Sentiment140
```python
# Dans config.py, augmenter la mémoire
SPARK_CONFIG = {
    "driver_memory": "8g",      # au lieu de 2g
    "executor_memory": "4g",    # au lieu de 2g
}

# OU utiliser un échantillon
df = df.limit(500000)  # Seulement 500K tweets
```

### Téléchargement très lent
```bash
# Utiliser wget (plus rapide)
cd data/raw
wget http://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip
unzip trainingandtestdata.zip
mv training.1600000.processed.noemoticon.csv sentiment140.csv
```

---

## ✅ Checklist de Démarrage

- [ ] Exécuter `python download_dataset.py`
- [ ] Choisir dataset (1 pour Sentiment140)
- [ ] Attendre le téléchargement (2-5 min)
- [ ] Vérifier : `ls -lh data/raw/sentiment140.csv`
- [ ] Lancer : `cd src && python main_pipeline.py`
- [ ] Profiter des résultats ! 🎉

---

## 📞 Support

- Script de téléchargement : `download_dataset.py`
- Configuration : `src/config.py`
- Loader : `src/data_loader_social.py`
- Pipeline : `src/main_pipeline.py`

**Tout est automatisé !** 🚀
