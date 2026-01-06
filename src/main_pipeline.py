"""
Pipeline principal - Social Media Sentiment Analysis
Exécute le pipeline complet de bout en bout
"""
import logging
import time
from pathlib import Path

from data_loader_social import SocialMediaDataLoader
from data_processing_nlp import NLPDataProcessor
from sentiment_analysis import SocialMediaAnalytics
from ml_sentiment_classifier import SentimentClassifier
from visualization import SocialMediaVisualizer
from config import OUTPUT_DIR, MODELS_DIR

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """
    Pipeline complet d'analyse de sentiment
    """
    logger.info("\n" + "="*80)
    logger.info("🚀 DÉBUT DU PIPELINE COMPLET - SOCIAL MEDIA SENTIMENT ANALYSIS")
    logger.info("="*80 + "\n")
    
    start_time = time.time()
    
    # Initialisation
    loader = SocialMediaDataLoader()
    processor = NLPDataProcessor()
    analyzer = SocialMediaAnalytics()
    classifier = SentimentClassifier()
    visualizer = SocialMediaVisualizer(output_dir=OUTPUT_DIR)
    
    try:
        # ===== ÉTAPE 1: CHARGEMENT DES DONNÉES =====
        logger.info("\n📥 ÉTAPE 1/5: Chargement des données...")
        logger.info("-" * 60)
        
        # Vérifier si un vrai dataset existe
        sentiment140_path = Path("../data/raw/sentiment140.csv")
        twitter_airline_path = Path("../data/raw/twitter_airline.csv")
        
        if sentiment140_path.exists():
            logger.info("🎯 Utilisation du dataset Sentiment140 (1.6M tweets)")
            df = loader.load_twitter_sentiment140(str(sentiment140_path))
            logger.info("💡 Dataset réel détecté et chargé!")
        
        elif twitter_airline_path.exists():
            logger.info("🎯 Utilisation du dataset Twitter Airline (14K tweets)")
            df = loader.load_csv(str(twitter_airline_path), 
                                text_col="text", 
                                label_col="airline_sentiment")
            logger.info("💡 Dataset réel détecté et chargé!")
        
        else:
            logger.info("⚠️  Aucun dataset réel trouvé")
            logger.info("💡 Utilisation du dataset synthétique (100K posts)")
            logger.info("   Pour télécharger de vraies données: python ../download_dataset.py")
            df = loader.create_sample_dataset(num_samples=100000)
        
        loader.show_data_info(df)
        
        # ===== ÉTAPE 2: PREPROCESSING NLP =====
        logger.info("\n🔧 ÉTAPE 2/5: Preprocessing NLP...")
        logger.info("-" * 60)
        
        df_processed = processor.apply_full_pipeline(df, text_col='text')
        
        # Sauvegarder les données traitées (optionnel)
        # output_path = str(PROCESSED_DATA_DIR / "processed_data.parquet")
        # loader.save_dataframe(df_processed, output_path)
        
        # ===== ÉTAPE 3: ANALYSES EXPLORATOIRES =====
        logger.info("\n📊 ÉTAPE 3/5: Analyses exploratoires...")
        logger.info("-" * 60)
        
        analysis_results = analyzer.run_full_analysis(df_processed)
        
        # ===== ÉTAPE 4: MACHINE LEARNING =====
        logger.info("\n🤖 ÉTAPE 4/5: Machine Learning...")
        logger.info("-" * 60)
        
        # Préparer les features
        df_ml, prep_model = classifier.prepare_features(df_processed)
        
        # Train/test split
        train_df, test_df = classifier.train_test_split(
            df_ml,
            test_size=0.2,
            seed=42
        )
        
        # Comparer plusieurs modèles
        ml_results, best_model_name = classifier.compare_models(train_df, test_df)
        
        # Sauvegarder le meilleur modèle (optionnel)
        # model_path = str(MODELS_DIR / f"{best_model_name}_model")
        # classifier.save_model(model_path)
        # logger.info(f"✅ Meilleur modèle sauvegardé: {model_path}")
        
        # ===== ÉTAPE 5: VISUALISATIONS =====
        logger.info("\n📊 ÉTAPE 5/5: Création des visualisations...")
        logger.info("-" * 60)
        
        # Convertir en pandas pour visualisation (échantillon si trop gros)
        sample_size = min(df_processed.count(), 50000)
        logger.info(f"Échantillon pour visualisation: {sample_size:,} lignes")
        
        df_sample = df_processed.limit(sample_size)
        df_pandas = df_sample.select(
            'text', 'sentiment_label', 'timestamp', 'topic',
            'retweet_count', 'favorite_count', 'word_count',
            'text_length', 'hashtag_count'
        ).toPandas()
        
        # Créer le dashboard complet
        visualizer.create_dashboard(df_pandas, save=True)
        
        # Visualiser les performances ML
        visualizer.plot_ml_performance(ml_results, save=True)
        
        # ===== RÉSUMÉ FINAL =====
        elapsed = time.time() - start_time
        
        logger.info("\n" + "="*80)
        logger.info("✅ PIPELINE TERMINÉ AVEC SUCCÈS")
        logger.info("="*80)
        logger.info(f"\n⏱️  Temps total d'exécution: {elapsed:.2f}s ({elapsed/60:.2f} minutes)")
        
        logger.info(f"\n📊 STATISTIQUES FINALES:")
        logger.info(f"  - Posts traités: {df_processed.count():,}")
        logger.info(f"  - Features créées: {len(df_processed.columns)}")
        logger.info(f"  - Meilleur modèle: {best_model_name}")
        logger.info(f"  - Accuracy: {ml_results[best_model_name]['accuracy']:.4f}")
        logger.info(f"  - Graphiques générés: {len(list(OUTPUT_DIR.glob('*.png')))}")
        
        logger.info(f"\n📁 SORTIES:")
        logger.info(f"  - Visualisations: {OUTPUT_DIR}/")
        logger.info(f"  - Modèles: {MODELS_DIR}/")
        
        logger.info("\n💡 PROCHAINES ÉTAPES:")
        logger.info("  1. Analyser les visualisations dans output/")
        logger.info("  2. Affiner les hyperparamètres du modèle")
        logger.info("  3. Tester sur d'autres datasets")
        logger.info("  4. Déployer le modèle en production")
        
    except Exception as e:
        logger.error(f"\n❌ ERREUR: {str(e)}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Toujours arrêter Spark proprement
        loader.stop()
        logger.info("\n🛑 Session Spark arrêtée")


if __name__ == "__main__":
    main()
