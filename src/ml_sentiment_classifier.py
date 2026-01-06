"""
Machine Learning distribué pour classification de sentiment
Utilise Spark MLlib pour entraînement sur données massives
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, when
from pyspark.ml.feature import VectorAssembler, StringIndexer, HashingTF, IDF
from pyspark.ml.classification import (
    LogisticRegression, RandomForestClassifier, 
    NaiveBayes, LinearSVC
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml import Pipeline
import logging
import time
from config import ML_CONFIG, MODELS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentClassifier:
    """Classe pour classification de sentiment avec Spark ML"""
    
    def __init__(self, target_col='sentiment_label'):
        """
        Initialise le classifier
        
        Args:
            target_col: Colonne cible (sentiment_label)
        """
        self.target_col = target_col
        self.model = None
        self.pipeline = None
        self.metrics = {}
    
    def prepare_features(self, df):
        """
        Prépare les features pour le ML
        - TF-IDF depuis les tokens
        - Features numériques (longueur, hashtags, etc.)
        
        Args:
            df: DataFrame avec tokens et features
        
        Returns:
            DataFrame prêt pour ML
        """
        logger.info("🔧 Préparation des features ML...")
        
        # Vérifier les colonnes nécessaires
        if 'tokens' not in df.columns:
            raise ValueError("Colonne 'tokens' requise (faire preprocessing NLP d'abord)")
        
        # 1. Créer TF-IDF depuis les tokens
        logger.info("  📊 Création TF-IDF...")
        hashing_tf = HashingTF(
            inputCol="tokens",
            outputCol="raw_features",
            numFeatures=ML_CONFIG.get('tfidf_features', 1000)
        )
        
        idf = IDF(
            inputCol="raw_features",
            outputCol="tfidf_features"
        )
        
        # 2. Features numériques supplémentaires
        numeric_features = [
            'text_length', 'word_count', 'avg_word_length',
            'uppercase_ratio', 'exclamation_count', 'question_count',
            'emoji_count', 'hashtag_count', 'mention_count'
        ]
        
        available_features = [f for f in numeric_features if f in df.columns]
        logger.info(f"  ✓ Features numériques: {len(available_features)}")
        
        # 3. Encoder le label cible (string -> index)
        label_indexer = StringIndexer(
            inputCol=self.target_col,
            outputCol="label",
            handleInvalid="keep"
        )
        
        # 4. Assembler toutes les features
        # On va d'abord créer le TF-IDF, puis tout assembler
        stages = [hashing_tf, idf, label_indexer]
        
        # Pipeline pour TF-IDF et label
        prep_pipeline = Pipeline(stages=stages)
        prep_model = prep_pipeline.fit(df)
        df_with_tfidf = prep_model.transform(df)
        
        # Maintenant assembler TF-IDF + features numériques
        if available_features:
            assembler = VectorAssembler(
                inputCols=['tfidf_features'] + available_features,
                outputCol="features",
                handleInvalid="skip"
            )
        else:
            # Si pas de features numériques, renommer tfidf_features
            df_with_tfidf = df_with_tfidf.withColumnRenamed('tfidf_features', 'features')
            assembler = None
        
        if assembler:
            df_final = assembler.transform(df_with_tfidf)
        else:
            df_final = df_with_tfidf
        
        # Sélectionner uniquement features et label
        df_ml = df_final.select('features', 'label', self.target_col)
        
        logger.info("✅ Features prêtes pour ML")
        
        return df_ml, prep_model
    
    def train_test_split(self, df, test_size=0.2, seed=42):
        """
        Divise en train/test
        
        Args:
            df: DataFrame préparé
            test_size: Proportion du test
            seed: Random seed
        
        Returns:
            train_df, test_df
        """
        logger.info(f"📂 Division train/test ({int((1-test_size)*100)}%/{int(test_size*100)}%)...")
        
        train_df, test_df = df.randomSplit([1-test_size, test_size], seed=seed)
        
        train_count = train_df.count()
        test_count = test_df.count()
        
        logger.info(f"  - Train: {train_count:,} samples")
        logger.info(f"  - Test: {test_count:,} samples")
        
        return train_df, test_df
    
    def train_model(self, train_df, model_type='logistic_regression'):
        """
        Entraîne un modèle de classification
        
        Args:
            train_df: DataFrame d'entraînement
            model_type: Type de modèle
        
        Returns:
            Modèle entraîné
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"🤖 ENTRAÎNEMENT: {model_type.upper()}")
        logger.info(f"{'='*60}\n")
        
        start_time = time.time()
        
        # Choisir le modèle
        if model_type == 'logistic_regression':
            model = LogisticRegression(
                featuresCol='features',
                labelCol='label',
                maxIter=100,
                regParam=0.01
            )
        elif model_type == 'random_forest':
            model = RandomForestClassifier(
                featuresCol='features',
                labelCol='label',
                numTrees=100,
                maxDepth=10,
                seed=ML_CONFIG['random_seed']
            )
        elif model_type == 'naive_bayes':
            model = NaiveBayes(
                featuresCol='features',
                labelCol='label',
                smoothing=1.0
            )
        elif model_type == 'svm':
            model = LinearSVC(
                featuresCol='features',
                labelCol='label',
                maxIter=100,
                regParam=0.01
            )
        else:
            raise ValueError(f"Modèle non supporté: {model_type}")
        
        logger.info("⏳ Entraînement en cours...")
        self.model = model.fit(train_df)
        
        elapsed = time.time() - start_time
        logger.info(f"✅ Entraînement terminé en {elapsed:.2f}s")
        
        return self.model
    
    def evaluate_model(self, test_df):
        """
        Évalue le modèle
        
        Args:
            test_df: DataFrame de test
        
        Returns:
            Dict avec métriques
        """
        logger.info(f"\n{'='*60}")
        logger.info("📊 ÉVALUATION DU MODÈLE")
        logger.info(f"{'='*60}\n")
        
        # Prédictions
        logger.info("🔮 Génération des prédictions...")
        predictions = self.model.transform(test_df)
        
        # Calculer les métriques
        evaluator_accuracy = MulticlassClassificationEvaluator(
            labelCol='label',
            predictionCol='prediction',
            metricName='accuracy'
        )
        
        evaluator_f1 = MulticlassClassificationEvaluator(
            labelCol='label',
            predictionCol='prediction',
            metricName='f1'
        )
        
        evaluator_precision = MulticlassClassificationEvaluator(
            labelCol='label',
            predictionCol='prediction',
            metricName='weightedPrecision'
        )
        
        evaluator_recall = MulticlassClassificationEvaluator(
            labelCol='label',
            predictionCol='prediction',
            metricName='weightedRecall'
        )
        
        accuracy = evaluator_accuracy.evaluate(predictions)
        f1 = evaluator_f1.evaluate(predictions)
        precision = evaluator_precision.evaluate(predictions)
        recall = evaluator_recall.evaluate(predictions)
        
        # Stocker les métriques
        self.metrics = {
            'accuracy': round(accuracy, 4),
            'f1_score': round(f1, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4)
        }
        
        # Afficher
        logger.info("📈 MÉTRIQUES DE PERFORMANCE:\n")
        logger.info(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        logger.info(f"  F1-Score:  {f1:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall:    {recall:.4f}")
        
        # Interprétation
        if accuracy > 0.85:
            logger.info("\n  ✅ Excellent modèle (Accuracy > 85%)")
        elif accuracy > 0.75:
            logger.info("\n  ✔️  Bon modèle (Accuracy > 75%)")
        elif accuracy > 0.65:
            logger.info("\n  ⚠️  Modèle acceptable (Accuracy > 65%)")
        else:
            logger.info("\n  ❌ Modèle à améliorer (Accuracy < 65%)")
        
        # Matrice de confusion
        logger.info("\n🔍 Matrice de confusion:")
        confusion_matrix = (predictions.groupBy('label', 'prediction')
                           .count()
                           .orderBy('label', 'prediction'))
        confusion_matrix.show()
        
        # Exemples de prédictions
        logger.info("\n💬 Exemples de prédictions:\n")
        (predictions.select(self.target_col, 'label', 'prediction')
         .limit(10)
         .show(truncate=False))
        
        return self.metrics, predictions
    
    def compare_models(self, train_df, test_df):
        """
        Compare plusieurs modèles
        
        Args:
            train_df, test_df: DataFrames
        
        Returns:
            Résultats de comparaison
        """
        logger.info(f"\n{'='*60}")
        logger.info("🏆 COMPARAISON DE MODÈLES")
        logger.info(f"{'='*60}\n")
        
        models_to_test = ['logistic_regression', 'naive_bayes', 'random_forest']
        results = {}
        
        for model_type in models_to_test:
            try:
                logger.info(f"\n{'─'*60}")
                logger.info(f"Test: {model_type}")
                logger.info(f"{'─'*60}")
                
                # Entraîner
                self.train_model(train_df, model_type)
                
                # Évaluer
                metrics, _ = self.evaluate_model(test_df)
                results[model_type] = metrics
                
            except Exception as e:
                logger.error(f"❌ Erreur avec {model_type}: {str(e)}")
                results[model_type] = {'error': str(e)}
        
        # Résumé
        logger.info(f"\n{'='*60}")
        logger.info("📊 RÉSUMÉ")
        logger.info(f"{'='*60}\n")
        
        logger.info(f"{'Modèle':<25} {'Accuracy':>10} {'F1':>10} {'Precision':>12}")
        logger.info("─" * 60)
        
        for model_name, metrics in results.items():
            if 'error' not in metrics:
                logger.info(
                    f"{model_name:<25} "
                    f"{metrics['accuracy']:>10.4f} "
                    f"{metrics['f1_score']:>10.4f} "
                    f"{metrics['precision']:>12.4f}"
                )
        
        # Meilleur modèle
        best_model = max(
            [m for m in results.items() if 'error' not in m[1]],
            key=lambda x: x[1]['accuracy']
        )
        
        logger.info(f"\n🏆 Meilleur: {best_model[0]} (Accuracy={best_model[1]['accuracy']:.4f})")
        
        return results, best_model[0]
    
    def save_model(self, path):
        """Sauvegarde le modèle"""
        if self.model:
            logger.info(f"💾 Sauvegarde: {path}")
            self.model.write().overwrite().save(path)
            logger.info("✅ Sauvegardé")


def main():
    """Pipeline ML complet"""
    from data_loader_social import SocialMediaDataLoader
    from data_processing_nlp import NLPDataProcessor
    
    loader = SocialMediaDataLoader()
    processor = NLPDataProcessor()
    classifier = SentimentClassifier()
    
    try:
        # 1. Charger les données
        logger.info("📥 Chargement...")
        df = loader.create_sample_dataset(num_samples=50000)
        
        # 2. Preprocessing NLP
        logger.info("🔧 Preprocessing NLP...")
        df_processed = processor.apply_full_pipeline(df)
        
        # 3. Préparer features ML
        df_ml, _ = classifier.prepare_features(df_processed)
        
        # 4. Train/test split
        train_df, test_df = classifier.train_test_split(df_ml)
        
        # 5. Comparer les modèles
        results, best_model = classifier.compare_models(train_df, test_df)
        
        # 6. Sauvegarder le meilleur
        # model_path = str(MODELS_DIR / "sentiment_classifier")
        # classifier.save_model(model_path)
        
    finally:
        loader.stop()


if __name__ == "__main__":
    main()
