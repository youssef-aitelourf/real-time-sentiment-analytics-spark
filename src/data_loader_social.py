"""
Module de chargement des données Social Media avec PySpark
Support pour Twitter, Reddit, et autres plateformes
"""
import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, TimestampType, LongType
from config import SPARK_CONFIG, DATA_URLS, RAW_DATA_DIR
import logging
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SocialMediaDataLoader:
    """Classe pour charger des données de réseaux sociaux avec Spark"""
    
    def __init__(self):
        """Initialise la session Spark"""
        self.spark = self._create_spark_session()
        
    def _create_spark_session(self):
        """Crée une session Spark optimisée pour NLP"""
        logger.info("🚀 Initialisation de Spark pour Social Media Analytics...")
        
        spark = (SparkSession.builder
                .appName(SPARK_CONFIG["app_name"])
                .master(SPARK_CONFIG["master"])
                .config("spark.driver.memory", SPARK_CONFIG["driver_memory"])
                .config("spark.executor.memory", SPARK_CONFIG["executor_memory"])
                .config("spark.sql.shuffle.partitions", SPARK_CONFIG["shuffle_partitions"])
                .config("spark.sql.adaptive.enabled", "true")
                .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
                .config("spark.driver.extraJavaOptions", "-Djava.security.manager=allow")
                .config("spark.executor.extraJavaOptions", "-Djava.security.manager=allow")
                .getOrCreate())
        
        logger.info(f"✅ Spark {spark.version} - Prêt pour NLP distribué")
        return spark
    
    def create_sample_dataset(self, num_samples=10000):
        """
        Crée un dataset d'exemple pour tester (simule des tweets)
        
        Args:
            num_samples: Nombre d'échantillons à générer
        
        Returns:
            DataFrame Spark
        """
        logger.info(f"🔨 Création d'un dataset d'exemple ({num_samples:,} tweets)...")
        
        # Exemples de tweets par sentiment
        positive_samples = [
            "I love this product! Best purchase ever!",
            "Amazing service, highly recommend!",
            "What a beautiful day! Feeling grateful 😊",
            "Just got my dream job! So excited!",
            "This movie is absolutely fantastic!",
            "Great experience, will definitely come back!",
            "Awesome team, great work everyone! 🎉",
            "Best vacation ever! Can't wait to return!"
        ]
        
        negative_samples = [
            "Worst experience ever. Never again.",
            "Terrible customer service, very disappointed.",
            "This product is broken. Waste of money!",
            "Horrible weather today, stuck inside 😞",
            "Lost my wallet today. What a disaster!",
            "The service was awful and overpriced.",
            "Not happy with this purchase at all.",
            "Frustrated with the long wait times."
        ]
        
        neutral_samples = [
            "Just arrived at the office.",
            "Meeting scheduled for 3pm today.",
            "Reading a book about data science.",
            "The weather is cloudy this morning.",
            "Going to the store to buy groceries.",
            "Watching TV tonight.",
            "Train is running on time today.",
            "Had lunch at the cafeteria."
        ]
        
        import random
        from datetime import datetime, timedelta
        
        # Générer des données
        data = []
        start_date = datetime(2025, 1, 1)
        
        for i in range(num_samples):
            sentiment = random.choice([0, 1, 2])  # 0=neg, 1=neutral, 2=pos
            
            if sentiment == 0:
                text = random.choice(negative_samples)
                label = "negative"
            elif sentiment == 1:
                text = random.choice(neutral_samples)
                label = "neutral"
            else:
                text = random.choice(positive_samples)
                label = "positive"
            
            # Ajouter de la variabilité
            text = f"{text} #{random.choice(['data', 'tech', 'life', 'news'])}"
            
            timestamp = start_date + timedelta(seconds=random.randint(0, 365*24*3600))
            
            data.append((
                i,
                text,
                label,
                sentiment,
                f"user_{random.randint(1, 1000)}",
                timestamp,
                random.randint(0, 1000),  # retweets
                random.randint(0, 5000),  # likes
                random.choice(["Twitter", "Reddit", "Facebook"])
            ))
        
        # Créer le DataFrame
        schema = StructType([
            StructField("id", IntegerType(), False),
            StructField("text", StringType(), False),
            StructField("sentiment_label", StringType(), False),
            StructField("sentiment", IntegerType(), False),
            StructField("user", StringType(), True),
            StructField("timestamp", TimestampType(), True),
            StructField("retweet_count", IntegerType(), True),
            StructField("favorite_count", IntegerType(), True),
            StructField("platform", StringType(), True)
        ])
        
        df = self.spark.createDataFrame(data, schema)
        df.cache()
        
        count = df.count()
        logger.info(f"✅ Dataset créé: {count:,} posts")
        
        return df
    
    def load_twitter_sentiment140(self, path):
        """
        Charge le dataset Sentiment140 (1.6M tweets)
        Format: target,ids,date,flag,user,text
        
        Args:
            path: Chemin vers le fichier CSV
        
        Returns:
            DataFrame Spark
        """
        logger.info(f"📥 Chargement du dataset Sentiment140...")
        start_time = time.time()
        
        try:
            # Schéma pour Sentiment140
            schema = StructType([
                StructField("sentiment", IntegerType(), False),  # 0=neg, 4=pos
                StructField("ids", StringType(), True),
                StructField("date", StringType(), True),
                StructField("flag", StringType(), True),
                StructField("user", StringType(), True),
                StructField("text", StringType(), False)
            ])
            
            df = (self.spark.read
                  .option("header", "false")
                  .option("encoding", "ISO-8859-1")
                  .schema(schema)
                  .csv(path))
            
            df.cache()
            count = df.count()
            elapsed = time.time() - start_time
            
            logger.info(f"✅ Chargé {count:,} tweets en {elapsed:.2f}s")
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Erreur: {str(e)}")
            raise
    
    def load_csv(self, path, text_col="text", label_col="sentiment"):
        """
        Charge un fichier CSV générique avec texte et labels
        
        Args:
            path: Chemin du fichier
            text_col: Nom de la colonne texte
            label_col: Nom de la colonne label
        
        Returns:
            DataFrame Spark
        """
        logger.info(f"📂 Chargement CSV: {path}")
        start_time = time.time()
        
        try:
            df = (self.spark.read
                  .option("header", "true")
                  .option("inferSchema", "true")
                  .option("multiLine", "true")
                  .option("escape", '"')
                  .csv(path))
            
            # Vérifier les colonnes requises
            if text_col not in df.columns:
                raise ValueError(f"Colonne '{text_col}' non trouvée")
            
            df.cache()
            count = df.count()
            elapsed = time.time() - start_time
            
            logger.info(f"✅ Chargé {count:,} lignes en {elapsed:.2f}s")
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Erreur: {str(e)}")
            raise
    
    def load_json(self, path):
        """
        Charge des données JSON (format Reddit/Twitter API)
        
        Args:
            path: Chemin du fichier JSON
        
        Returns:
            DataFrame Spark
        """
        logger.info(f"📂 Chargement JSON: {path}")
        
        try:
            df = self.spark.read.json(path)
            df.cache()
            
            count = df.count()
            logger.info(f"✅ Chargé {count:,} posts")
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Erreur: {str(e)}")
            raise
    
    def show_data_info(self, df):
        """Affiche les informations du dataset"""
        logger.info("\n" + "="*60)
        logger.info("📊 INFORMATIONS DU DATASET")
        logger.info("="*60)
        
        count = df.count()
        num_cols = len(df.columns)
        
        logger.info(f"Lignes: {count:,}")
        logger.info(f"Colonnes: {num_cols}")
        
        logger.info("\n🔍 Schéma:")
        df.printSchema()
        
        logger.info("\n👀 Aperçu (5 premières lignes):")
        df.show(5, truncate=50)
        
        # Distribution des sentiments si disponible
        if 'sentiment' in df.columns or 'sentiment_label' in df.columns:
            logger.info("\n📊 Distribution des sentiments:")
            sent_col = 'sentiment_label' if 'sentiment_label' in df.columns else 'sentiment'
            df.groupBy(sent_col).count().orderBy('count', ascending=False).show()
        
        return {
            "num_rows": count,
            "num_cols": num_cols,
            "columns": df.columns
        }
    
    def save_dataframe(self, df, path, format="parquet", mode="overwrite"):
        """Sauvegarde le DataFrame"""
        logger.info(f"💾 Sauvegarde dans: {path}")
        start_time = time.time()
        
        try:
            if format == "parquet":
                df.write.mode(mode).parquet(path)
            elif format == "csv":
                df.write.mode(mode).option("header", "true").csv(path)
            elif format == "json":
                df.write.mode(mode).json(path)
            
            elapsed = time.time() - start_time
            logger.info(f"✅ Sauvegarde terminée en {elapsed:.2f}s")
            
        except Exception as e:
            logger.error(f"❌ Erreur: {str(e)}")
            raise
    
    def stop(self):
        """Arrête Spark"""
        if self.spark:
            logger.info("🛑 Arrêt de Spark...")
            self.spark.stop()


def main():
    """Exemple d'utilisation"""
    loader = SocialMediaDataLoader()
    
    try:
        # Option 1: Créer un dataset d'exemple
        logger.info("\n🎯 Création d'un dataset d'exemple...")
        df = loader.create_sample_dataset(num_samples=100000)
        
        # Afficher les infos
        info = loader.show_data_info(df)
        
        # Sauvegarder
        output_path = str(RAW_DATA_DIR / "social_media_sample.parquet")
        loader.save_dataframe(df, output_path)
        
        # Option 2: Charger un fichier existant
        # df = loader.load_csv("path/to/twitter_data.csv")
        
    finally:
        loader.stop()


if __name__ == "__main__":
    main()
