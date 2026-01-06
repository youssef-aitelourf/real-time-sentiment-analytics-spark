"""
Module de chargement des données avec PySpark
Gestion optimisée des datasets volumineux
"""
import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, DoubleType, StringType, TimestampType
from config import SPARK_CONFIG, DATA_URLS, RAW_DATA_DIR
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SparkDataLoader:
    """Classe pour charger et initialiser les données avec Spark"""
    
    def __init__(self):
        """Initialise la session Spark avec configuration optimisée"""
        self.spark = self._create_spark_session()
        
    def _create_spark_session(self):
        """Crée une session Spark avec configuration personnalisée"""
        logger.info("🚀 Initialisation de la session Spark...")
        
        spark = (SparkSession.builder
                .appName(SPARK_CONFIG["app_name"])
                .master(SPARK_CONFIG["master"])
                .config("spark.driver.memory", SPARK_CONFIG["driver_memory"])
                .config("spark.executor.memory", SPARK_CONFIG["executor_memory"])
                .config("spark.sql.shuffle.partitions", SPARK_CONFIG["shuffle_partitions"])
                .config("spark.dynamicAllocation.enabled", SPARK_CONFIG["dynamic_allocation"])
                .config("spark.sql.adaptive.enabled", "true")  # Optimisation adaptative
                .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
                .getOrCreate())
        
        # Afficher la configuration
        logger.info(f"✅ Spark version: {spark.version}")
        logger.info(f"✅ Master: {spark.sparkContext.master}")
        
        return spark
    
    def load_data_from_url(self, url, cache=True):
        """
        Charge les données depuis une URL (format Parquet)
        
        Args:
            url: URL du fichier parquet
            cache: Cache le DataFrame en mémoire pour accélérer les opérations
        
        Returns:
            DataFrame Spark
        """
        logger.info(f"📥 Chargement des données depuis: {url}")
        start_time = time.time()
        
        try:
            # PySpark peut lire directement depuis une URL
            df = self.spark.read.parquet(url)
            
            if cache:
                df.cache()
            
            count = df.count()
            elapsed = time.time() - start_time
            
            logger.info(f"✅ Chargé {count:,} lignes en {elapsed:.2f}s")
            logger.info(f"📊 Nombre de partitions: {df.rdd.getNumPartitions()}")
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Erreur lors du chargement: {str(e)}")
            raise
    
    def load_multiple_files(self, urls):
        """
        Charge et combine plusieurs fichiers Parquet
        Utile pour analyser plusieurs mois de données
        
        Args:
            urls: Liste d'URLs des fichiers parquet
        
        Returns:
            DataFrame Spark combiné
        """
        logger.info(f"📥 Chargement de {len(urls)} fichiers...")
        start_time = time.time()
        
        try:
            # Lire tous les fichiers en une seule opération (optimisé)
            df = self.spark.read.parquet(*urls)
            df.cache()
            
            count = df.count()
            elapsed = time.time() - start_time
            
            logger.info(f"✅ Total chargé: {count:,} lignes en {elapsed:.2f}s")
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Erreur: {str(e)}")
            raise
    
    def load_local_data(self, path, file_format="parquet"):
        """
        Charge des données depuis un fichier local
        
        Args:
            path: Chemin du fichier
            file_format: Format du fichier (parquet, csv, json)
        
        Returns:
            DataFrame Spark
        """
        logger.info(f"📂 Chargement depuis: {path}")
        start_time = time.time()
        
        try:
            if file_format == "parquet":
                df = self.spark.read.parquet(path)
            elif file_format == "csv":
                df = self.spark.read.csv(path, header=True, inferSchema=True)
            elif file_format == "json":
                df = self.spark.read.json(path)
            else:
                raise ValueError(f"Format non supporté: {file_format}")
            
            df.cache()
            count = df.count()
            elapsed = time.time() - start_time
            
            logger.info(f"✅ Chargé {count:,} lignes en {elapsed:.2f}s")
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Erreur: {str(e)}")
            raise
    
    def show_data_info(self, df):
        """
        Affiche les informations sur le DataFrame
        
        Args:
            df: DataFrame Spark
        """
        logger.info("\n" + "="*60)
        logger.info("📊 INFORMATIONS DU DATASET")
        logger.info("="*60)
        
        # Nombre de lignes et colonnes
        count = df.count()
        num_cols = len(df.columns)
        logger.info(f"Lignes: {count:,}")
        logger.info(f"Colonnes: {num_cols}")
        
        # Schéma
        logger.info("\n🔍 Schéma:")
        df.printSchema()
        
        # Aperçu des données
        logger.info("\n👀 Aperçu (5 premières lignes):")
        df.show(5, truncate=False)
        
        # Statistiques mémoire
        logger.info(f"\n💾 Nombre de partitions: {df.rdd.getNumPartitions()}")
        
        return {
            "num_rows": count,
            "num_cols": num_cols,
            "num_partitions": df.rdd.getNumPartitions(),
            "columns": df.columns
        }
    
    def save_dataframe(self, df, path, format="parquet", mode="overwrite"):
        """
        Sauvegarde un DataFrame dans différents formats
        
        Args:
            df: DataFrame à sauvegarder
            path: Chemin de destination
            format: Format de sortie (parquet, csv, json)
            mode: Mode d'écriture (overwrite, append)
        """
        logger.info(f"💾 Sauvegarde des données dans: {path}")
        start_time = time.time()
        
        try:
            if format == "parquet":
                df.write.mode(mode).parquet(path)
            elif format == "csv":
                df.write.mode(mode).csv(path, header=True)
            elif format == "json":
                df.write.mode(mode).json(path)
            else:
                raise ValueError(f"Format non supporté: {format}")
            
            elapsed = time.time() - start_time
            logger.info(f"✅ Sauvegarde terminée en {elapsed:.2f}s")
            
        except Exception as e:
            logger.error(f"❌ Erreur lors de la sauvegarde: {str(e)}")
            raise
    
    def stop(self):
        """Arrête la session Spark"""
        if self.spark:
            logger.info("🛑 Arrêt de la session Spark...")
            self.spark.stop()


def main():
    """Exemple d'utilisation"""
    # Initialiser le loader
    loader = SparkDataLoader()
    
    try:
        # Charger un mois de données (sample)
        logger.info("\n🎯 Chargement du dataset NYC Taxi...")
        df = loader.load_data_from_url(DATA_URLS["sample"])
        
        # Afficher les informations
        info = loader.show_data_info(df)
        
        # Sauvegarder localement (optionnel)
        # output_path = RAW_DATA_DIR / "yellow_taxi_sample.parquet"
        # loader.save_dataframe(df, str(output_path))
        
    finally:
        # Toujours arrêter Spark proprement
        loader.stop()


if __name__ == "__main__":
    main()
