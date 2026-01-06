"""
Module de preprocessing NLP avec PySpark
Nettoyage, tokenization et feature engineering pour texte
"""
import re
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, udf, length, lower, regexp_replace, split, size, trim,
    when, lit, array_contains, explode, countDistinct, hour,
    dayofweek, avg, count as spark_count
)
from pyspark.sql.types import StringType, IntegerType, ArrayType, FloatType
from pyspark.ml.feature import (
    Tokenizer, StopWordsRemover, HashingTF, IDF, 
    CountVectorizer, NGram, Word2Vec
)
import logging
from config import NLP_CONFIG, CLEANING_THRESHOLDS, TOPIC_KEYWORDS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NLPDataProcessor:
    """Classe pour le preprocessing NLP avec PySpark"""
    
    def __init__(self):
        """Initialise le processeur NLP"""
        self.config = NLP_CONFIG
        self.cleaning_stats = {}
    
    def clean_text(self, df, text_col="text"):
        """
        Nettoyage de base du texte
        - Supprime URLs, mentions, caractères spéciaux
        - Normalise les espaces
        
        Args:
            df: DataFrame Spark
            text_col: Nom de la colonne texte
        
        Returns:
            DataFrame avec colonne 'clean_text'
        """
        logger.info("🧹 Nettoyage du texte...")
        initial_count = df.count()
        
        # Créer une colonne temporaire
        df = df.withColumn('clean_text', col(text_col))
        
        # 1. Convertir en minuscules
        df = df.withColumn('clean_text', lower(col('clean_text')))
        
        # 2. Supprimer les URLs si configuré
        if self.config['remove_urls']:
            url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
            df = df.withColumn('clean_text', 
                              regexp_replace('clean_text', url_pattern, ''))
        
        # 3. Supprimer les mentions (@username)
        if self.config['remove_mentions']:
            df = df.withColumn('clean_text', 
                              regexp_replace('clean_text', r'@\w+', ''))
        
        # 4. Garder/Supprimer les hashtags
        if self.config['remove_hashtags']:
            df = df.withColumn('clean_text', 
                              regexp_replace('clean_text', r'#\w+', ''))
        else:
            # Remplacer # par espace mais garder le mot
            df = df.withColumn('clean_text', 
                              regexp_replace('clean_text', r'#', ' '))
        
        # 5. Supprimer caractères spéciaux (garder lettres, chiffres, espaces)
        df = df.withColumn('clean_text', 
                          regexp_replace('clean_text', r'[^a-z0-9\s]', ' '))
        
        # 6. Normaliser les espaces multiples
        df = df.withColumn('clean_text', 
                          regexp_replace('clean_text', r'\s+', ' '))
        
        # 7. Trim les espaces en début/fin
        df = df.withColumn('clean_text', trim(col('clean_text')))
        
        # 8. Filtrer les textes trop courts ou trop longs
        df = df.filter(
            (length('clean_text') >= CLEANING_THRESHOLDS['min_text_length']) &
            (length('clean_text') <= CLEANING_THRESHOLDS['max_text_length'])
        )
        
        final_count = df.count()
        removed = initial_count - final_count
        
        logger.info(f"✅ Nettoyage terminé: {final_count:,} textes conservés")
        logger.info(f"❌ Supprimé: {removed:,} textes ({(removed/initial_count*100):.2f}%)")
        
        self.cleaning_stats['removed_count'] = removed
        self.cleaning_stats['remaining_count'] = final_count
        
        return df
    
    def tokenize_and_remove_stopwords(self, df, input_col='clean_text'):
        """
        Tokenization et suppression des stopwords
        
        Args:
            df: DataFrame avec texte nettoyé
            input_col: Colonne d'entrée
        
        Returns:
            DataFrame avec tokens
        """
        logger.info("🔤 Tokenization et suppression des stopwords...")
        
        # 1. Tokenization
        tokenizer = Tokenizer(inputCol=input_col, outputCol="tokens_raw")
        df = tokenizer.transform(df)
        
        # 2. Supprimer les stopwords
        if self.config['remove_stopwords']:
            remover = StopWordsRemover(
                inputCol="tokens_raw",
                outputCol="tokens",
                stopWords=StopWordsRemover.loadDefaultStopWords(self.config['language'])
            )
            df = remover.transform(df)
        else:
            df = df.withColumnRenamed('tokens_raw', 'tokens')
        
        # 3. Filtrer les tokens trop courts
        min_len = self.config['min_token_length']
        filter_udf = udf(lambda tokens: [t for t in tokens if len(t) >= min_len], ArrayType(StringType()))
        df = df.withColumn('tokens', filter_udf(col('tokens')))
        
        # 4. Compter les mots
        df = df.withColumn('word_count', size(col('tokens')))
        
        # 5. Filtrer les textes avec trop peu de mots
        df = df.filter(
            col('word_count') >= CLEANING_THRESHOLDS['min_word_count']
        )
        
        logger.info("✅ Tokenization terminée")
        
        return df
    
    def extract_text_features(self, df):
        """
        Extrait des features textuelles
        
        Args:
            df: DataFrame avec texte et tokens
        
        Returns:
            DataFrame avec features
        """
        logger.info("⚙️ Extraction des features textuelles...")
        
        # 1. Longueur du texte original
        df = df.withColumn('text_length', length(col('text')))
        
        # 2. Longueur moyenne des mots
        @udf(FloatType())
        def avg_word_length(tokens):
            if not tokens or len(tokens) == 0:
                return 0.0
            return sum(len(word) for word in tokens) / len(tokens)
        
        df = df.withColumn('avg_word_length', avg_word_length(col('tokens')))
        
        # 3. Ratio de lettres majuscules (dans texte original)
        @udf(FloatType())
        def uppercase_ratio(text):
            if not text or len(text) == 0:
                return 0.0
            return sum(1 for c in text if c.isupper()) / len(text)
        
        df = df.withColumn('uppercase_ratio', uppercase_ratio(col('text')))
        
        # 4. Nombre de points d'exclamation
        @udf(IntegerType())
        def count_exclamations(text):
            return text.count('!') if text else 0
        
        df = df.withColumn('exclamation_count', count_exclamations(col('text')))
        
        # 5. Nombre de points d'interrogation
        @udf(IntegerType())
        def count_questions(text):
            return text.count('?') if text else 0
        
        df = df.withColumn('question_count', count_questions(col('text')))
        
        # 6. Nombre de hashtags
        @udf(IntegerType())
        def count_hashtags(text):
            return len(re.findall(r'#\w+', text)) if text else 0
        
        df = df.withColumn('hashtag_count', count_hashtags(col('text')))
        
        # 7. Nombre de mentions
        @udf(IntegerType())
        def count_mentions(text):
            return len(re.findall(r'@\w+', text)) if text else 0
        
        df = df.withColumn('mention_count', count_mentions(col('text')))
        
        # 8. Détection d'emojis (basique)
        @udf(IntegerType())
        def count_emojis(text):
            if not text:
                return 0
            # Pattern simple pour détecter certains emojis
            emoji_pattern = re.compile("["
                                     u"\U0001F600-\U0001F64F"  # emoticons
                                     u"\U0001F300-\U0001F5FF"  # symbols & pictographs
                                     u"\U0001F680-\U0001F6FF"  # transport & map symbols
                                     u"\U0001F1E0-\U0001F1FF"  # flags
                                     "]+", flags=re.UNICODE)
            return len(emoji_pattern.findall(text))
        
        df = df.withColumn('emoji_count', count_emojis(col('text')))
        
        logger.info("✅ Features textuelles extraites")
        
        return df
    
    def create_tfidf_features(self, df, num_features=1000):
        """
        Crée des features TF-IDF
        
        Args:
            df: DataFrame avec tokens
            num_features: Nombre de features TF-IDF
        
        Returns:
            DataFrame avec vecteur TF-IDF
        """
        logger.info(f"📊 Création des features TF-IDF ({num_features} features)...")
        
        # HashingTF pour convertir tokens en features
        hashing_tf = HashingTF(
            inputCol="tokens",
            outputCol="raw_features",
            numFeatures=num_features
        )
        featurized_df = hashing_tf.transform(df)
        
        # IDF pour pondérer
        idf = IDF(inputCol="raw_features", outputCol="tfidf_features")
        idf_model = idf.fit(featurized_df)
        df_tfidf = idf_model.transform(featurized_df)
        
        logger.info("✅ TF-IDF créé")
        
        return df_tfidf
    
    def detect_topics(self, df):
        """
        Détecte les topics basés sur des mots-clés
        
        Args:
            df: DataFrame avec tokens
        
        Returns:
            DataFrame avec colonne 'topic'
        """
        logger.info("🏷️  Détection des topics...")
        
        # Fonction pour détecter le topic principal
        @udf(StringType())
        def detect_topic(tokens):
            if not tokens:
                return "general"
            
            tokens_set = set(tokens)
            topic_scores = {}
            
            for topic, keywords in TOPIC_KEYWORDS.items():
                score = sum(1 for kw in keywords if kw.lower() in tokens_set)
                if score > 0:
                    topic_scores[topic] = score
            
            if topic_scores:
                return max(topic_scores.items(), key=lambda x: x[1])[0]
            return "general"
        
        df = df.withColumn('topic', detect_topic(col('tokens')))
        
        # Afficher la distribution
        logger.info("\n📊 Distribution des topics:")
        df.groupBy('topic').count().orderBy('count', ascending=False).show()
        
        return df
    
    def apply_full_pipeline(self, df, text_col='text'):
        """
        Pipeline complet de preprocessing NLP
        
        Args:
            df: DataFrame brut
            text_col: Nom de la colonne texte
        
        Returns:
            DataFrame transformé
        """
        logger.info("\n" + "="*60)
        logger.info("🚀 DÉBUT DU PIPELINE NLP")
        logger.info("="*60 + "\n")
        
        # 1. Nettoyage
        df = self.clean_text(df, text_col)
        
        # 2. Tokenization
        df = self.tokenize_and_remove_stopwords(df)
        
        # 3. Features textuelles
        df = self.extract_text_features(df)
        
        # 4. Détection de topics
        df = self.detect_topics(df)
        
        # 5. Créer sentiment_label si la colonne sentiment existe
        if 'sentiment' in df.columns:
            df = df.withColumn('sentiment_label',
                             when(col('sentiment') == 0, 'negative')
                             .when(col('sentiment') == 2, 'neutral')
                             .when(col('sentiment') == 4, 'positive')
                             .otherwise('neutral'))
        
        # 6. TF-IDF (optionnel, pour ML)
        # df = self.create_tfidf_features(df)
        
        logger.info("\n" + "="*60)
        logger.info("✅ PIPELINE NLP TERMINÉ")
        logger.info("="*60 + "\n")
        
        return df


def main():
    """Exemple d'utilisation"""
    from data_loader_social import SocialMediaDataLoader
    
    loader = SocialMediaDataLoader()
    processor = NLPDataProcessor()
    
    try:
        # Charger les données
        logger.info("📥 Chargement des données...")
        df = loader.create_sample_dataset(num_samples=10000)
        
        logger.info("\nDonnées brutes:")
        df.select('text', 'sentiment_label').show(5, truncate=50)
        
        # Appliquer le pipeline NLP
        df_processed = processor.apply_full_pipeline(df)
        
        logger.info("\nDonnées traitées:")
        df_processed.select('text', 'clean_text', 'word_count', 'topic').show(5, truncate=40)
        
        # Statistiques
        logger.info("\n📊 Statistiques finales:")
        df_processed.select('word_count', 'text_length', 'hashtag_count').describe().show()
        
    finally:
        loader.stop()


if __name__ == "__main__":
    main()
