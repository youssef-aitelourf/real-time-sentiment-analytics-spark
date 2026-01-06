"""
Module de nettoyage et transformation des données avec PySpark
Utilisation intensive de Spark DataFrame API
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, when, hour, dayofweek, minute, year, month,
    unix_timestamp, round as spark_round, lit, avg, stddev,
    datediff, current_date, expr, count, isnull
)
from pyspark.sql.window import Window
import logging
from config import CLEANING_THRESHOLDS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SparkDataProcessor:
    """Classe pour le nettoyage et la transformation des données"""
    
    def __init__(self):
        """Initialise le processeur"""
        self.thresholds = CLEANING_THRESHOLDS
        self.cleaning_stats = {}
    
    def clean_data(self, df):
        """
        Nettoyage complet des données
        - Suppression des valeurs nulles
        - Filtrage des valeurs aberrantes
        - Correction des types
        
        Args:
            df: DataFrame Spark brut
        
        Returns:
            DataFrame nettoyé avec statistiques
        """
        logger.info("🧹 Début du nettoyage des données...")
        initial_count = df.count()
        
        # 1. Supprimer les lignes avec valeurs nulles critiques
        df_clean = df.dropna(subset=[
            'tpep_pickup_datetime', 
            'tpep_dropoff_datetime',
            'trip_distance',
            'total_amount'
        ])
        after_null = df_clean.count()
        logger.info(f"❌ Supprimé {initial_count - after_null:,} lignes avec valeurs nulles")
        
        # 2. Filtrer la distance de trajet
        df_clean = df_clean.filter(
            (col('trip_distance') >= self.thresholds['min_trip_distance']) &
            (col('trip_distance') <= self.thresholds['max_trip_distance'])
        )
        after_distance = df_clean.count()
        logger.info(f"❌ Supprimé {after_null - after_distance:,} lignes (distance aberrante)")
        
        # 3. Filtrer le montant du trajet
        df_clean = df_clean.filter(
            (col('fare_amount') >= self.thresholds['min_fare_amount']) &
            (col('fare_amount') <= self.thresholds['max_fare_amount'])
        )
        after_fare = df_clean.count()
        logger.info(f"❌ Supprimé {after_distance - after_fare:,} lignes (montant aberrant)")
        
        # 4. Filtrer le nombre de passagers
        df_clean = df_clean.filter(
            (col('passenger_count').isNotNull()) &
            (col('passenger_count') >= self.thresholds['min_passenger_count']) &
            (col('passenger_count') <= self.thresholds['max_passenger_count'])
        )
        after_passengers = df_clean.count()
        logger.info(f"❌ Supprimé {after_fare - after_passengers:,} lignes (nb passagers)")
        
        # 5. Filtrer les dates invalides (pickup < dropoff)
        df_clean = df_clean.filter(
            col('tpep_dropoff_datetime') > col('tpep_pickup_datetime')
        )
        after_dates = df_clean.count()
        logger.info(f"❌ Supprimé {after_passengers - after_dates:,} lignes (dates invalides)")
        
        final_count = df_clean.count()
        removed_pct = ((initial_count - final_count) / initial_count) * 100
        
        logger.info(f"✅ Nettoyage terminé: {final_count:,} lignes conservées")
        logger.info(f"📊 Taux de suppression: {removed_pct:.2f}%")
        
        # Statistiques de nettoyage
        self.cleaning_stats = {
            'initial_count': initial_count,
            'final_count': final_count,
            'removed_count': initial_count - final_count,
            'removed_percentage': removed_pct
        }
        
        return df_clean
    
    def create_features(self, df):
        """
        Création de features pour le ML (Feature Engineering)
        
        Args:
            df: DataFrame nettoyé
        
        Returns:
            DataFrame avec nouvelles features
        """
        logger.info("⚙️ Feature Engineering en cours...")
        
        # 1. Calculer la durée du trajet en minutes
        df = df.withColumn(
            'trip_duration_minutes',
            (unix_timestamp('tpep_dropoff_datetime') - 
             unix_timestamp('tpep_pickup_datetime')) / 60
        )
        
        # 2. Filtrer les durées aberrantes
        df = df.filter(
            (col('trip_duration_minutes') >= self.thresholds['min_trip_duration_sec'] / 60) &
            (col('trip_duration_minutes') <= self.thresholds['max_trip_duration_sec'] / 60)
        )
        
        # 3. Extraire les features temporelles
        df = df.withColumn('hour', hour('tpep_pickup_datetime'))
        df = df.withColumn('day_of_week', dayofweek('tpep_pickup_datetime'))
        df = df.withColumn('month', month('tpep_pickup_datetime'))
        df = df.withColumn('year', year('tpep_pickup_datetime'))
        
        # 4. Créer des catégories d'heure (rush hour, etc.)
        df = df.withColumn(
            'time_period',
            when((col('hour') >= 7) & (col('hour') <= 9), 'morning_rush')
            .when((col('hour') >= 17) & (col('hour') <= 19), 'evening_rush')
            .when((col('hour') >= 22) | (col('hour') <= 5), 'night')
            .otherwise('off_peak')
        )
        
        # 5. Catégorie de jour (weekend vs semaine)
        df = df.withColumn(
            'is_weekend',
            when(col('day_of_week').isin([1, 7]), 1).otherwise(0)  # 1=Dimanche, 7=Samedi
        )
        
        # 6. Vitesse moyenne (km/h)
        df = df.withColumn(
            'avg_speed_mph',
            spark_round(col('trip_distance') / (col('trip_duration_minutes') / 60), 2)
        )
        
        # 7. Coût par mile
        df = df.withColumn(
            'cost_per_mile',
            spark_round(col('total_amount') / col('trip_distance'), 2)
        )
        
        # 8. Catégorie de distance
        df = df.withColumn(
            'distance_category',
            when(col('trip_distance') < 2, 'short')
            .when(col('trip_distance') < 5, 'medium')
            .when(col('trip_distance') < 10, 'long')
            .otherwise('very_long')
        )
        
        # 9. Indicateur de pourboire généreux (>20% du fare)
        df = df.withColumn(
            'generous_tip',
            when(col('tip_amount') > (col('fare_amount') * 0.2), 1).otherwise(0)
        )
        
        logger.info("✅ Feature Engineering terminé")
        logger.info(f"📊 Nouvelles colonnes créées: {9}")
        
        return df
    
    def get_data_quality_report(self, df):
        """
        Génère un rapport de qualité des données
        
        Args:
            df: DataFrame
        
        Returns:
            Dict avec statistiques de qualité
        """
        logger.info("📋 Génération du rapport de qualité...")
        
        total_rows = df.count()
        
        # Compter les valeurs nulles par colonne
        null_counts = {}
        for col_name in df.columns:
            null_count = df.filter(col(col_name).isNull()).count()
            null_pct = (null_count / total_rows) * 100 if total_rows > 0 else 0
            null_counts[col_name] = {
                'null_count': null_count,
                'null_percentage': round(null_pct, 2)
            }
        
        # Afficher les colonnes avec le plus de nulls
        logger.info("\n🔍 Colonnes avec valeurs nulles:")
        for col_name, stats in sorted(null_counts.items(), 
                                      key=lambda x: x[1]['null_count'], 
                                      reverse=True)[:5]:
            if stats['null_count'] > 0:
                logger.info(f"  - {col_name}: {stats['null_count']:,} ({stats['null_percentage']}%)")
        
        report = {
            'total_rows': total_rows,
            'total_columns': len(df.columns),
            'null_counts': null_counts,
            'cleaning_stats': self.cleaning_stats
        }
        
        return report
    
    def apply_transformations(self, df):
        """
        Pipeline complet de transformation
        
        Args:
            df: DataFrame brut
        
        Returns:
            DataFrame transformé et prêt pour le ML
        """
        logger.info("\n" + "="*60)
        logger.info("🚀 DÉBUT DU PIPELINE DE TRANSFORMATION")
        logger.info("="*60 + "\n")
        
        # 1. Nettoyage
        df_clean = self.clean_data(df)
        
        # 2. Feature Engineering
        df_features = self.create_features(df_clean)
        
        # 3. Rapport de qualité
        quality_report = self.get_data_quality_report(df_features)
        
        logger.info("\n" + "="*60)
        logger.info("✅ PIPELINE TERMINÉ")
        logger.info("="*60 + "\n")
        
        return df_features, quality_report


def main():
    """Exemple d'utilisation"""
    from data_loader import SparkDataLoader
    from config import DATA_URLS
    
    # Charger les données
    loader = SparkDataLoader()
    processor = SparkDataProcessor()
    
    try:
        logger.info("Chargement des données...")
        df = loader.load_data_from_url(DATA_URLS["sample"])
        
        logger.info("\nDonnées brutes:")
        df.show(5)
        
        # Appliquer les transformations
        df_transformed, quality_report = processor.apply_transformations(df)
        
        logger.info("\nDonnées transformées:")
        df_transformed.show(5)
        
        # Afficher les nouvelles colonnes
        logger.info("\nNouvelles colonnes créées:")
        new_cols = [c for c in df_transformed.columns if c not in df.columns]
        for col in new_cols:
            logger.info(f"  - {col}")
        
    finally:
        loader.stop()


if __name__ == "__main__":
    main()
