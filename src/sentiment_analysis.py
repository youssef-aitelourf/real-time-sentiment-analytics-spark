"""
Analyses exploratoires pour Social Media avec Spark
Sentiment analysis, topic trends, engagement metrics
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, count, avg, sum as spark_sum, max as spark_max,
    min as spark_min, desc, asc, hour, dayofweek, date_format,
    when, countDistinct, explode, round as spark_round, length
)
from pyspark.sql.window import Window
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SocialMediaAnalytics:
    """Classe pour analyses de données social media avec PySpark"""
    
    def __init__(self):
        """Initialise l'analyseur"""
        self.analysis_results = {}
    
    def sentiment_distribution(self, df):
        """
        Analyse la distribution des sentiments
        
        Args:
            df: DataFrame avec colonne sentiment
        
        Returns:
            Distribution des sentiments
        """
        logger.info("\n" + "="*60)
        logger.info("😊 ANALYSE DES SENTIMENTS")
        logger.info("="*60 + "\n")
        
        # Distribution globale
        logger.info("📊 Distribution globale:")
        sentiment_dist = (df.groupBy('sentiment_label')
                         .agg(count('*').alias('count'))
                         .withColumn('percentage', 
                                   spark_round(col('count') * 100.0 / df.count(), 2))
                         .orderBy(desc('count')))
        
        sentiment_dist.show()
        
        # Statistiques par sentiment
        if 'text_length' in df.columns:
            logger.info("\n📏 Longueur moyenne du texte par sentiment:")
            (df.groupBy('sentiment_label')
             .agg(avg('text_length').alias('avg_length'),
                  avg('word_count').alias('avg_words'))
             .orderBy('sentiment_label')
             .show())
        
        self.analysis_results['sentiment_distribution'] = sentiment_dist.collect()
        return sentiment_dist
    
    def topic_analysis(self, df):
        """
        Analyse des topics et leur sentiment
        
        Args:
            df: DataFrame avec colonnes topic et sentiment
        
        Returns:
            Statistiques par topic
        """
        logger.info("\n" + "="*60)
        logger.info("🏷️  ANALYSE DES TOPICS")
        logger.info("="*60 + "\n")
        
        if 'topic' not in df.columns:
            logger.warning("⚠️ Colonne 'topic' non trouvée")
            return None
        
        # Distribution des topics
        logger.info("📊 Distribution des topics:")
        topic_dist = (df.groupBy('topic')
                     .agg(count('*').alias('count'))
                     .orderBy(desc('count')))
        topic_dist.show()
        
        # Sentiment par topic
        logger.info("\n😊 Sentiment dominant par topic:")
        topic_sentiment = (df.groupBy('topic', 'sentiment_label')
                          .agg(count('*').alias('count'))
                          .orderBy('topic', desc('count')))
        topic_sentiment.show(20)
        
        # Topic le plus positif/négatif
        logger.info("\n🎯 Sentiment moyen par topic:")
        sentiment_map = when(col('sentiment_label') == 'positive', 1)\
                       .when(col('sentiment_label') == 'neutral', 0)\
                       .otherwise(-1)
        
        topic_sentiment_score = (df.withColumn('sentiment_score', sentiment_map)
                                .groupBy('topic')
                                .agg(count('*').alias('count'),
                                     avg('sentiment_score').alias('avg_sentiment'))
                                .orderBy(desc('avg_sentiment')))
        topic_sentiment_score.show()
        
        self.analysis_results['topic_analysis'] = topic_dist.collect()
        return topic_dist
    
    def temporal_trends(self, df):
        """
        Analyse des tendances temporelles
        
        Args:
            df: DataFrame avec timestamp
        
        Returns:
            Tendances temporelles
        """
        logger.info("\n" + "="*60)
        logger.info("⏰ ANALYSE TEMPORELLE")
        logger.info("="*60 + "\n")
        
        if 'timestamp' not in df.columns:
            logger.warning("⚠️ Colonne 'timestamp' non trouvée")
            return None
        
        # Ajouter des colonnes temporelles si pas déjà présentes
        if 'hour' not in df.columns:
            df = df.withColumn('hour', hour('timestamp'))
        if 'day_of_week' not in df.columns:
            df = df.withColumn('day_of_week', dayofweek('timestamp'))
        
        # 1. Activité par heure
        logger.info("🕐 Activité par heure de la journée:")
        hourly_activity = (df.groupBy('hour')
                          .agg(count('*').alias('post_count'))
                          .orderBy('hour'))
        hourly_activity.show(24)
        
        # 2. Activité par jour de la semaine
        logger.info("\n📅 Activité par jour de la semaine:")
        day_names = ['Dimanche', 'Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi']
        
        daily_activity = (df.groupBy('day_of_week')
                         .agg(count('*').alias('post_count'))
                         .orderBy('day_of_week'))
        daily_activity.show()
        
        # 3. Sentiment par heure
        logger.info("\n😊 Sentiment par heure:")
        hourly_sentiment = (df.groupBy('hour', 'sentiment_label')
                           .agg(count('*').alias('count'))
                           .orderBy('hour', 'sentiment_label'))
        hourly_sentiment.show(24)
        
        self.analysis_results['temporal_trends'] = hourly_activity.collect()
        return hourly_activity
    
    def engagement_analysis(self, df):
        """
        Analyse des métriques d'engagement
        
        Args:
            df: DataFrame avec métriques d'engagement
        
        Returns:
            Statistiques d'engagement
        """
        logger.info("\n" + "="*60)
        logger.info("📈 ANALYSE D'ENGAGEMENT")
        logger.info("="*60 + "\n")
        
        engagement_cols = ['retweet_count', 'favorite_count']
        available_cols = [c for c in engagement_cols if c in df.columns]
        
        if not available_cols:
            logger.warning("⚠️ Colonnes d'engagement non trouvées")
            return None
        
        # Statistiques globales
        logger.info("📊 Statistiques d'engagement:")
        df.select(available_cols).describe().show()
        
        # Engagement par sentiment
        logger.info("\n😊 Engagement par sentiment:")
        engagement_by_sentiment = df.groupBy('sentiment_label').agg(
            *[avg(c).alias(f'avg_{c}') for c in available_cols]
        ).orderBy('sentiment_label')
        engagement_by_sentiment.show()
        
        # Top posts les plus engageants
        if 'retweet_count' in df.columns:
            logger.info("\n🔥 Top 10 posts les plus retweetés:")
            (df.select('text', 'retweet_count', 'sentiment_label')
             .orderBy(desc('retweet_count'))
             .show(10, truncate=60))
        
        # Engagement par topic
        if 'topic' in df.columns:
            logger.info("\n🏷️  Engagement moyen par topic:")
            topic_engagement = df.groupBy('topic').agg(
                count('*').alias('count'),
                *[avg(c).alias(f'avg_{c}') for c in available_cols]
            ).orderBy(desc('count'))
            topic_engagement.show()
        
        return engagement_by_sentiment
    
    def platform_comparison(self, df):
        """
        Compare les différentes plateformes
        
        Args:
            df: DataFrame avec colonne platform
        
        Returns:
            Comparaison des plateformes
        """
        logger.info("\n" + "="*60)
        logger.info("🌐 COMPARAISON DES PLATEFORMES")
        logger.info("="*60 + "\n")
        
        if 'platform' not in df.columns:
            logger.warning("⚠️ Colonne 'platform' non trouvée")
            return None
        
        # Distribution par plateforme
        logger.info("📊 Distribution par plateforme:")
        platform_dist = (df.groupBy('platform')
                        .agg(count('*').alias('count'))
                        .orderBy(desc('count')))
        platform_dist.show()
        
        # Sentiment par plateforme
        logger.info("\n😊 Sentiment par plateforme:")
        platform_sentiment = (df.groupBy('platform', 'sentiment_label')
                             .agg(count('*').alias('count'))
                             .orderBy('platform', desc('count')))
        platform_sentiment.show()
        
        return platform_dist
    
    def user_analysis(self, df):
        """
        Analyse des utilisateurs
        
        Args:
            df: DataFrame avec colonne user
        
        Returns:
            Statistiques utilisateurs
        """
        logger.info("\n" + "="*60)
        logger.info("👥 ANALYSE DES UTILISATEURS")
        logger.info("="*60 + "\n")
        
        if 'user' not in df.columns:
            logger.warning("⚠️ Colonne 'user' non trouvée")
            return None
        
        # Nombre d'utilisateurs uniques
        unique_users = df.select('user').distinct().count()
        total_posts = df.count()
        avg_posts_per_user = total_posts / unique_users if unique_users > 0 else 0
        
        logger.info(f"👤 Utilisateurs uniques: {unique_users:,}")
        logger.info(f"📝 Posts totaux: {total_posts:,}")
        logger.info(f"📊 Posts moyens par utilisateur: {avg_posts_per_user:.2f}")
        
        # Top utilisateurs les plus actifs
        logger.info("\n🔥 Top 10 utilisateurs les plus actifs:")
        top_users = (df.groupBy('user')
                    .agg(count('*').alias('post_count'))
                    .orderBy(desc('post_count'))
                    .limit(10))
        top_users.show()
        
        return top_users
    
    def hashtag_analysis(self, df):
        """
        Analyse des hashtags (si disponible dans le texte)
        
        Args:
            df: DataFrame avec texte
        
        Returns:
            Statistiques des hashtags
        """
        logger.info("\n" + "="*60)
        logger.info("#️⃣ ANALYSE DES HASHTAGS")
        logger.info("="*60 + "\n")
        
        if 'hashtag_count' in df.columns:
            # Distribution du nombre de hashtags
            logger.info("📊 Distribution du nombre de hashtags:")
            (df.groupBy('hashtag_count')
             .agg(count('*').alias('count'))
             .orderBy('hashtag_count')
             .show(10))
            
            # Moyenne de hashtags par sentiment
            logger.info("\n😊 Hashtags moyens par sentiment:")
            (df.groupBy('sentiment_label')
             .agg(avg('hashtag_count').alias('avg_hashtags'))
             .show())
        
        return None
    
    def run_full_analysis(self, df):
        """
        Execute toutes les analyses
        
        Args:
            df: DataFrame Spark transformé
        
        Returns:
            Dict avec tous les résultats
        """
        logger.info("\n" + "="*70)
        logger.info("🚀 ANALYSE EXPLORATOIRE COMPLÈTE - SOCIAL MEDIA")
        logger.info("="*70)
        
        # 1. Distribution des sentiments
        self.sentiment_distribution(df)
        
        # 2. Analyse des topics
        self.topic_analysis(df)
        
        # 3. Tendances temporelles
        self.temporal_trends(df)
        
        # 4. Engagement
        self.engagement_analysis(df)
        
        # 5. Comparaison plateformes
        self.platform_comparison(df)
        
        # 6. Analyse utilisateurs
        self.user_analysis(df)
        
        # 7. Hashtags
        self.hashtag_analysis(df)
        
        logger.info("\n" + "="*70)
        logger.info("✅ ANALYSE EXPLORATOIRE TERMINÉE")
        logger.info("="*70 + "\n")
        
        return self.analysis_results


def main():
    """Exemple d'utilisation"""
    from data_loader_social import SocialMediaDataLoader
    from data_processing_nlp import NLPDataProcessor
    
    loader = SocialMediaDataLoader()
    processor = NLPDataProcessor()
    analyzer = SocialMediaAnalytics()
    
    try:
        # Charger les données
        logger.info("📥 Chargement des données...")
        df = loader.create_sample_dataset(num_samples=50000)
        
        # Preprocessing NLP
        logger.info("🔧 Preprocessing NLP...")
        df_processed = processor.apply_full_pipeline(df)
        
        # Lancer l'analyse complète
        results = analyzer.run_full_analysis(df_processed)
        
    finally:
        loader.stop()


if __name__ == "__main__":
    main()
