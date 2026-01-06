"""
Module de Machine Learning distribué avec Spark MLlib
Entraînement et évaluation de modèles sur données massives
"""
from pyspark.sql import DataFrame
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor, LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline
from pyspark.sql.functions import col
import logging
import time
from config import ML_CONFIG, MODELS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SparkMLModel:
    """Classe pour entraîner des modèles ML distribués avec Spark"""
    
    def __init__(self, target_col='total_amount'):
        """
        Initialise le modèle ML
        
        Args:
            target_col: Colonne cible à prédire
        """
        self.target_col = target_col
        self.model = None
        self.pipeline = None
        self.metrics = {}
        self.feature_importance = None
    
    def prepare_features(self, df, feature_cols=None):
        """
        Prépare les features pour le ML
        - Sélectionne les colonnes pertinentes
        - Encode les variables catégorielles
        - Crée un vecteur de features
        
        Args:
            df: DataFrame Spark
            feature_cols: Liste des colonnes à utiliser comme features
        
        Returns:
            DataFrame avec colonne 'features' et 'label'
        """
        logger.info("🔧 Préparation des features pour le ML...")
        
        if feature_cols is None:
            feature_cols = ML_CONFIG['feature_columns']
        
        # Vérifier que les colonnes existent
        available_cols = [col for col in feature_cols if col in df.columns]
        logger.info(f"📊 Features utilisées: {available_cols}")
        
        # Séparer features numériques et catégorielles
        categorical_cols = []
        numeric_cols = []
        
        for col_name in available_cols:
            dtype = df.schema[col_name].dataType.typeName()
            if dtype in ['string']:
                categorical_cols.append(col_name)
            else:
                numeric_cols.append(col_name)
        
        logger.info(f"  - Numériques: {numeric_cols}")
        logger.info(f"  - Catégorielles: {categorical_cols}")
        
        # Pipeline de transformation
        stages = []
        
        # Encoder les variables catégorielles si présentes
        indexed_cols = []
        encoded_cols = []
        
        for cat_col in categorical_cols:
            indexer = StringIndexer(
                inputCol=cat_col, 
                outputCol=f"{cat_col}_index",
                handleInvalid="keep"
            )
            encoder = OneHotEncoder(
                inputCol=f"{cat_col}_index",
                outputCol=f"{cat_col}_encoded"
            )
            stages.extend([indexer, encoder])
            encoded_cols.append(f"{cat_col}_encoded")
        
        # Assembler toutes les features
        all_feature_cols = numeric_cols + encoded_cols
        assembler = VectorAssembler(
            inputCols=all_feature_cols,
            outputCol="features",
            handleInvalid="skip"
        )
        stages.append(assembler)
        
        # Créer le pipeline de préparation
        prep_pipeline = Pipeline(stages=stages)
        
        # Renommer la colonne cible en 'label'
        df = df.withColumnRenamed(self.target_col, 'label')
        
        # Appliquer les transformations
        logger.info("⚙️ Application des transformations...")
        prep_model = prep_pipeline.fit(df)
        df_prepared = prep_model.transform(df)
        
        # Sélectionner uniquement features et label
        df_final = df_prepared.select('features', 'label')
        
        logger.info("✅ Features préparées")
        return df_final, prep_model
    
    def train_test_split(self, df, test_size=0.2, seed=42):
        """
        Divise les données en train/test
        
        Args:
            df: DataFrame préparé
            test_size: Proportion du test set
            seed: Random seed pour reproductibilité
        
        Returns:
            train_df, test_df
        """
        logger.info(f"📂 Division des données (test={test_size*100}%)...")
        
        train_df, test_df = df.randomSplit([1-test_size, test_size], seed=seed)
        
        train_count = train_df.count()
        test_count = test_df.count()
        
        logger.info(f"  - Train: {train_count:,} lignes")
        logger.info(f"  - Test: {test_count:,} lignes")
        
        return train_df, test_df
    
    def train_model(self, train_df, model_type='random_forest'):
        """
        Entraîne un modèle de régression
        
        Args:
            train_df: DataFrame d'entraînement
            model_type: Type de modèle ('random_forest', 'gbt', 'linear_regression')
        
        Returns:
            Modèle entraîné
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"🤖 ENTRAÎNEMENT DU MODÈLE: {model_type.upper()}")
        logger.info(f"{'='*60}\n")
        
        start_time = time.time()
        
        # Choisir le modèle
        if model_type == 'random_forest':
            model = RandomForestRegressor(
                featuresCol='features',
                labelCol='label',
                numTrees=ML_CONFIG['num_trees'],
                maxDepth=ML_CONFIG['max_depth'],
                seed=ML_CONFIG['random_seed']
            )
        elif model_type == 'gbt':
            model = GBTRegressor(
                featuresCol='features',
                labelCol='label',
                maxIter=100,
                maxDepth=ML_CONFIG['max_depth'],
                seed=ML_CONFIG['random_seed']
            )
        elif model_type == 'linear_regression':
            model = LinearRegression(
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
        
        # Feature importance (si disponible)
        if hasattr(self.model, 'featureImportances'):
            self.feature_importance = self.model.featureImportances
            logger.info("\n📊 Feature Importance disponible")
        
        return self.model
    
    def evaluate_model(self, test_df):
        """
        Évalue le modèle sur le test set
        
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
        evaluator_rmse = RegressionEvaluator(
            labelCol='label',
            predictionCol='prediction',
            metricName='rmse'
        )
        
        evaluator_mae = RegressionEvaluator(
            labelCol='label',
            predictionCol='prediction',
            metricName='mae'
        )
        
        evaluator_r2 = RegressionEvaluator(
            labelCol='label',
            predictionCol='prediction',
            metricName='r2'
        )
        
        rmse = evaluator_rmse.evaluate(predictions)
        mae = evaluator_mae.evaluate(predictions)
        r2 = evaluator_r2.evaluate(predictions)
        
        # Stocker les métriques
        self.metrics = {
            'rmse': round(rmse, 3),
            'mae': round(mae, 3),
            'r2': round(r2, 3)
        }
        
        # Afficher les résultats
        logger.info("📈 MÉTRIQUES DE PERFORMANCE:\n")
        logger.info(f"  RMSE (Root Mean Squared Error): ${rmse:.3f}")
        logger.info(f"  MAE (Mean Absolute Error):      ${mae:.3f}")
        logger.info(f"  R² (Coefficient de détermination): {r2:.3f}")
        
        # Interprétation du R²
        if r2 > 0.9:
            logger.info("\n  ✅ Excellent modèle (R² > 0.9)")
        elif r2 > 0.7:
            logger.info("\n  ✔️  Bon modèle (R² > 0.7)")
        elif r2 > 0.5:
            logger.info("\n  ⚠️  Modèle acceptable (R² > 0.5)")
        else:
            logger.info("\n  ❌ Modèle à améliorer (R² < 0.5)")
        
        # Afficher quelques prédictions
        logger.info("\n🔍 Exemples de prédictions:\n")
        predictions.select('label', 'prediction').show(10, truncate=False)
        
        return self.metrics, predictions
    
    def compare_models(self, train_df, test_df):
        """
        Compare plusieurs modèles et retourne le meilleur
        
        Args:
            train_df: DataFrame d'entraînement
            test_df: DataFrame de test
        
        Returns:
            Dict avec résultats de comparaison
        """
        logger.info(f"\n{'='*60}")
        logger.info("🏆 COMPARAISON DE MODÈLES")
        logger.info(f"{'='*60}\n")
        
        models_to_test = ['random_forest', 'gbt', 'linear_regression']
        results = {}
        
        for model_type in models_to_test:
            try:
                logger.info(f"\n{'─'*60}")
                logger.info(f"Test du modèle: {model_type}")
                logger.info(f"{'─'*60}")
                
                # Entraîner
                self.train_model(train_df, model_type)
                
                # Évaluer
                metrics, _ = self.evaluate_model(test_df)
                
                results[model_type] = metrics
                
            except Exception as e:
                logger.error(f"❌ Erreur avec {model_type}: {str(e)}")
                results[model_type] = {'error': str(e)}
        
        # Afficher la comparaison
        logger.info(f"\n{'='*60}")
        logger.info("📊 RÉSUMÉ DE LA COMPARAISON")
        logger.info(f"{'='*60}\n")
        
        logger.info(f"{'Modèle':<20} {'RMSE':>10} {'MAE':>10} {'R²':>10}")
        logger.info("─" * 60)
        
        for model_name, metrics in results.items():
            if 'error' not in metrics:
                logger.info(
                    f"{model_name:<20} "
                    f"${metrics['rmse']:>9.2f} "
                    f"${metrics['mae']:>9.2f} "
                    f"{metrics['r2']:>10.3f}"
                )
        
        # Trouver le meilleur modèle (R² le plus élevé)
        best_model = max(
            [m for m in results.items() if 'error' not in m[1]],
            key=lambda x: x[1]['r2']
        )
        
        logger.info(f"\n🏆 Meilleur modèle: {best_model[0]} (R²={best_model[1]['r2']:.3f})")
        
        return results, best_model[0]
    
    def save_model(self, path):
        """
        Sauvegarde le modèle entraîné
        
        Args:
            path: Chemin de sauvegarde
        """
        if self.model:
            logger.info(f"💾 Sauvegarde du modèle dans: {path}")
            self.model.write().overwrite().save(path)
            logger.info("✅ Modèle sauvegardé")
        else:
            logger.warning("⚠️ Aucun modèle à sauvegarder")


def main():
    """Pipeline ML complet"""
    from data_loader import SparkDataLoader
    from data_processing import SparkDataProcessor
    from config import DATA_URLS
    
    loader = SparkDataLoader()
    processor = SparkDataProcessor()
    ml_model = SparkMLModel()
    
    try:
        # 1. Charger et transformer les données
        logger.info("📥 Chargement des données...")
        df = loader.load_data_from_url(DATA_URLS["sample"])
        
        logger.info("🔧 Transformation des données...")
        df_transformed, _ = processor.apply_transformations(df)
        
        # 2. Préparer les features
        df_ml, prep_pipeline = ml_model.prepare_features(df_transformed)
        
        # 3. Split train/test
        train_df, test_df = ml_model.train_test_split(
            df_ml, 
            test_size=ML_CONFIG['test_size'],
            seed=ML_CONFIG['random_seed']
        )
        
        # 4. Option A: Entraîner un seul modèle
        # ml_model.train_model(train_df, model_type=ML_CONFIG['model_type'])
        # metrics, predictions = ml_model.evaluate_model(test_df)
        
        # 4. Option B: Comparer plusieurs modèles
        comparison_results, best_model_name = ml_model.compare_models(train_df, test_df)
        
        # 5. Sauvegarder le meilleur modèle
        # model_path = str(MODELS_DIR / "best_model")
        # ml_model.save_model(model_path)
        
    finally:
        loader.stop()


if __name__ == "__main__":
    main()
