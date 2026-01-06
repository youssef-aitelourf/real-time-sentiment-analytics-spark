"""
Analyses exploratoires avec Spark DataFrame API
Statistiques descriptives et analyses avancées en distribué
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, count, avg, sum as spark_sum, min as spark_min, 
    max as spark_max, stddev, percentile_approx, corr,
    when, countDistinct, desc, asc, round as spark_round
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SparkExploratoryAnalysis:
    """Classe pour analyses exploratoires avec PySpark"""
    
    def __init__(self):
        """Initialise l'analyseur"""
        self.analysis_results = {}
    
    def descriptive_statistics(self, df):
        """
        Statistiques descriptives sur les colonnes numériques
        Utilise Spark DataFrame API pour calcul distribué
        
        Args:
            df: DataFrame Spark
        
        Returns:
            Dict avec statistiques
        """
        logger.info("\n" + "="*60)
        logger.info("📊 STATISTIQUES DESCRIPTIVES")
        logger.info("="*60 + "\n")
        
        # Colonnes numériques principales
        numeric_cols = [
            'trip_distance', 'fare_amount', 'tip_amount', 
            'total_amount', 'passenger_count', 'trip_duration_minutes'
        ]
        
        stats = {}
        
        for col_name in numeric_cols:
            if col_name in df.columns:
                logger.info(f"\n📈 {col_name.upper()}")
                logger.info("-" * 40)
                
                # Calculer les statistiques en une seule passe (optimisé)
                stats_df = df.select(
                    count(col_name).alias('count'),
                    avg(col_name).alias('mean'),
                    stddev(col_name).alias('std'),
                    spark_min(col_name).alias('min'),
                    percentile_approx(col_name, 0.25).alias('q25'),
                    percentile_approx(col_name, 0.50).alias('median'),
                    percentile_approx(col_name, 0.75).alias('q75'),
                    spark_max(col_name).alias('max')
                ).collect()[0]
                
                stats[col_name] = {
                    'count': stats_df['count'],
                    'mean': round(stats_df['mean'], 2) if stats_df['mean'] else None,
                    'std': round(stats_df['std'], 2) if stats_df['std'] else None,
                    'min': round(stats_df['min'], 2) if stats_df['min'] else None,
                    'q25': round(stats_df['q25'], 2) if stats_df['q25'] else None,
                    'median': round(stats_df['median'], 2) if stats_df['median'] else None,
                    'q75': round(stats_df['q75'], 2) if stats_df['q75'] else None,
                    'max': round(stats_df['max'], 2) if stats_df['max'] else None,
                }
                
                # Afficher
                for key, value in stats[col_name].items():
                    logger.info(f"  {key:10s}: {value:>15}")
        
        self.analysis_results['descriptive_stats'] = stats
        return stats
    
    def categorical_analysis(self, df):
        """
        Analyse des variables catégorielles
        
        Args:
            df: DataFrame Spark
        
        Returns:
            Dict avec distributions
        """
        logger.info("\n" + "="*60)
        logger.info("🏷️  ANALYSE DES VARIABLES CATÉGORIELLES")
        logger.info("="*60 + "\n")
        
        distributions = {}
        
        # 1. Distribution par période de la journée
        if 'time_period' in df.columns:
            logger.info("⏰ Distribution par période:")
            time_dist = (df.groupBy('time_period')
                        .agg(count('*').alias('count'),
                             avg('total_amount').alias('avg_amount'))
                        .orderBy(desc('count')))
            time_dist.show()
            distributions['time_period'] = time_dist.collect()
        
        # 2. Distribution par catégorie de distance
        if 'distance_category' in df.columns:
            logger.info("\n📏 Distribution par catégorie de distance:")
            dist_dist = (df.groupBy('distance_category')
                        .agg(count('*').alias('count'),
                             avg('total_amount').alias('avg_amount'))
                        .orderBy(desc('count')))
            dist_dist.show()
            distributions['distance_category'] = dist_dist.collect()
        
        # 3. Distribution weekend vs semaine
        if 'is_weekend' in df.columns:
            logger.info("\n📅 Weekend vs Semaine:")
            weekend_dist = (df.groupBy('is_weekend')
                           .agg(count('*').alias('count'),
                                avg('total_amount').alias('avg_amount'),
                                avg('trip_distance').alias('avg_distance'))
                           .orderBy('is_weekend'))
            weekend_dist.show()
            distributions['weekend'] = weekend_dist.collect()
        
        # 4. Top 10 zones de pickup
        if 'PULocationID' in df.columns:
            logger.info("\n🗺️  Top 10 zones de pickup:")
            top_pickup = (df.groupBy('PULocationID')
                         .agg(count('*').alias('count'))
                         .orderBy(desc('count'))
                         .limit(10))
            top_pickup.show()
            distributions['top_pickup_zones'] = top_pickup.collect()
        
        self.analysis_results['distributions'] = distributions
        return distributions
    
    def temporal_analysis(self, df):
        """
        Analyses temporelles (par heure, jour, etc.)
        
        Args:
            df: DataFrame Spark
        
        Returns:
            Dict avec analyses temporelles
        """
        logger.info("\n" + "="*60)
        logger.info("⏳ ANALYSE TEMPORELLE")
        logger.info("="*60 + "\n")
        
        temporal_stats = {}
        
        # 1. Analyse par heure de la journée
        if 'hour' in df.columns:
            logger.info("🕐 Statistiques par heure:")
            hourly_stats = (df.groupBy('hour')
                           .agg(count('*').alias('num_trips'),
                                avg('total_amount').alias('avg_amount'),
                                avg('trip_distance').alias('avg_distance'),
                                avg('trip_duration_minutes').alias('avg_duration'))
                           .orderBy('hour'))
            
            logger.info("\nTrafic par heure:")
            hourly_stats.select('hour', 'num_trips', 'avg_amount').show(24)
            temporal_stats['hourly'] = hourly_stats.collect()
        
        # 2. Analyse par jour de la semaine
        if 'day_of_week' in df.columns:
            logger.info("\n📆 Statistiques par jour de la semaine:")
            daily_stats = (df.groupBy('day_of_week')
                          .agg(count('*').alias('num_trips'),
                               avg('total_amount').alias('avg_amount'),
                               avg('trip_distance').alias('avg_distance'))
                          .orderBy('day_of_week'))
            daily_stats.show()
            temporal_stats['daily'] = daily_stats.collect()
        
        # 3. Heures de rush
        if 'time_period' in df.columns:
            logger.info("\n🚦 Comparaison heures de rush:")
            rush_comparison = (df.groupBy('time_period')
                              .agg(count('*').alias('num_trips'),
                                   avg('trip_duration_minutes').alias('avg_duration'),
                                   avg('avg_speed_mph').alias('avg_speed'))
                              .orderBy(desc('num_trips')))
            rush_comparison.show()
            temporal_stats['rush_hours'] = rush_comparison.collect()
        
        self.analysis_results['temporal'] = temporal_stats
        return temporal_stats
    
    def correlation_analysis(self, df):
        """
        Analyse de corrélation entre variables numériques
        
        Args:
            df: DataFrame Spark
        
        Returns:
            Dict avec corrélations
        """
        logger.info("\n" + "="*60)
        logger.info("🔗 ANALYSE DE CORRÉLATION")
        logger.info("="*60 + "\n")
        
        # Variables numériques à analyser
        numeric_vars = [
            'trip_distance', 'trip_duration_minutes', 'fare_amount',
            'tip_amount', 'total_amount', 'passenger_count'
        ]
        
        # Filtrer les colonnes existantes
        available_vars = [v for v in numeric_vars if v in df.columns]
        
        correlations = {}
        
        # Corrélations principales avec total_amount (target)
        logger.info("📊 Corrélations avec total_amount (variable cible):\n")
        
        for var in available_vars:
            if var != 'total_amount':
                correlation = df.select(corr('total_amount', var)).collect()[0][0]
                correlations[var] = round(correlation, 3) if correlation else None
                logger.info(f"  {var:30s}: {correlations[var]:>6}")
        
        # Corrélation distance vs durée
        if 'trip_distance' in df.columns and 'trip_duration_minutes' in df.columns:
            dist_time_corr = df.select(
                corr('trip_distance', 'trip_duration_minutes')
            ).collect()[0][0]
            logger.info(f"\n🎯 Corrélation distance-durée: {round(dist_time_corr, 3)}")
        
        self.analysis_results['correlations'] = correlations
        return correlations
    
    def business_insights(self, df):
        """
        Analyses business spécifiques aux taxis
        
        Args:
            df: DataFrame Spark
        
        Returns:
            Dict avec insights business
        """
        logger.info("\n" + "="*60)
        logger.info("💼 INSIGHTS BUSINESS")
        logger.info("="*60 + "\n")
        
        insights = {}
        
        # 1. Revenus totaux
        total_revenue = df.select(spark_sum('total_amount')).collect()[0][0]
        total_trips = df.count()
        avg_revenue_per_trip = total_revenue / total_trips if total_trips > 0 else 0
        
        logger.info(f"💰 Revenus totaux: ${total_revenue:,.2f}")
        logger.info(f"🚕 Nombre total de trajets: {total_trips:,}")
        logger.info(f"📊 Revenu moyen par trajet: ${avg_revenue_per_trip:.2f}")
        
        insights['total_revenue'] = round(total_revenue, 2)
        insights['total_trips'] = total_trips
        insights['avg_revenue_per_trip'] = round(avg_revenue_per_trip, 2)
        
        # 2. Analyse des pourboires
        if 'tip_amount' in df.columns and 'fare_amount' in df.columns:
            logger.info("\n💵 Analyse des pourboires:")
            
            tip_stats = df.select(
                avg('tip_amount').alias('avg_tip'),
                avg((col('tip_amount') / col('fare_amount')) * 100).alias('avg_tip_pct'),
                spark_sum('tip_amount').alias('total_tips')
            ).collect()[0]
            
            logger.info(f"  Pourboire moyen: ${tip_stats['avg_tip']:.2f}")
            logger.info(f"  Pourcentage moyen: {tip_stats['avg_tip_pct']:.1f}%")
            logger.info(f"  Total des pourboires: ${tip_stats['total_tips']:,.2f}")
            
            insights['tips'] = {
                'avg_tip': round(tip_stats['avg_tip'], 2),
                'avg_tip_pct': round(tip_stats['avg_tip_pct'], 2),
                'total_tips': round(tip_stats['total_tips'], 2)
            }
        
        # 3. Segments les plus rentables
        if 'distance_category' in df.columns:
            logger.info("\n📈 Segments par rentabilité:")
            profitability = (df.groupBy('distance_category')
                            .agg(count('*').alias('count'),
                                 spark_sum('total_amount').alias('revenue'),
                                 avg('total_amount').alias('avg_amount'))
                            .withColumn('revenue', spark_round('revenue', 2))
                            .withColumn('avg_amount', spark_round('avg_amount', 2))
                            .orderBy(desc('revenue')))
            profitability.show()
            insights['profitability_by_segment'] = profitability.collect()
        
        self.analysis_results['business_insights'] = insights
        return insights
    
    def run_full_analysis(self, df):
        """
        Execute toutes les analyses
        
        Args:
            df: DataFrame Spark transformé
        
        Returns:
            Dict avec tous les résultats
        """
        logger.info("\n" + "="*70)
        logger.info("🚀 LANCEMENT DE L'ANALYSE EXPLORATOIRE COMPLÈTE")
        logger.info("="*70)
        
        # 1. Statistiques descriptives
        self.descriptive_statistics(df)
        
        # 2. Analyse catégorielle
        self.categorical_analysis(df)
        
        # 3. Analyse temporelle
        self.temporal_analysis(df)
        
        # 4. Corrélations
        self.correlation_analysis(df)
        
        # 5. Insights business
        self.business_insights(df)
        
        logger.info("\n" + "="*70)
        logger.info("✅ ANALYSE EXPLORATOIRE TERMINÉE")
        logger.info("="*70 + "\n")
        
        return self.analysis_results


def main():
    """Exemple d'utilisation"""
    from data_loader import SparkDataLoader
    from data_processing import SparkDataProcessor
    from config import DATA_URLS
    
    loader = SparkDataLoader()
    processor = SparkDataProcessor()
    analyzer = SparkExploratoryAnalysis()
    
    try:
        # Charger et transformer les données
        logger.info("Chargement des données...")
        df = loader.load_data_from_url(DATA_URLS["sample"])
        
        logger.info("Transformation des données...")
        df_transformed, _ = processor.apply_transformations(df)
        
        # Lancer l'analyse complète
        results = analyzer.run_full_analysis(df_transformed)
        
    finally:
        loader.stop()


if __name__ == "__main__":
    main()
