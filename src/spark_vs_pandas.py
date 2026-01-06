"""
Comparaison de performance: PySpark vs Pandas
Benchmarks sur différentes opérations et tailles de données
"""
import time
import pandas as pd
from pyspark.sql import DataFrame as SparkDataFrame
from pyspark.sql.functions import col, avg, sum as spark_sum, count
import logging
from config import BENCHMARK_CONFIG
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SparkVsPandasBenchmark:
    """Classe pour comparer les performances Spark vs Pandas"""
    
    def __init__(self):
        """Initialise le benchmark"""
        self.results = []
        sns.set_style("whitegrid")
    
    def benchmark_operation(self, spark_df, operation_name, spark_func, pandas_func, num_runs=3):
        """
        Benchmark une opération spécifique
        
        Args:
            spark_df: DataFrame Spark
            operation_name: Nom de l'opération
            spark_func: Fonction à exécuter avec Spark
            pandas_func: Fonction à exécuter avec Pandas
            num_runs: Nombre d'exécutions pour la moyenne
        
        Returns:
            Dict avec résultats du benchmark
        """
        logger.info(f"\n{'─'*60}")
        logger.info(f"⚡ Benchmark: {operation_name}")
        logger.info(f"{'─'*60}")
        
        data_size = spark_df.count()
        
        # Benchmark Spark
        spark_times = []
        for i in range(num_runs):
            start = time.time()
            spark_result = spark_func(spark_df)
            # Forcer l'exécution avec une action
            if isinstance(spark_result, SparkDataFrame):
                spark_result.count()
            elapsed = time.time() - start
            spark_times.append(elapsed)
        
        avg_spark_time = sum(spark_times) / len(spark_times)
        
        # Convertir en Pandas et benchmark
        logger.info("  📊 Conversion en Pandas...")
        pandas_df = spark_df.toPandas()
        
        pandas_times = []
        for i in range(num_runs):
            start = time.time()
            pandas_result = pandas_func(pandas_df)
            elapsed = time.time() - start
            pandas_times.append(elapsed)
        
        avg_pandas_time = sum(pandas_times) / len(pandas_times)
        
        # Calculer le speedup
        speedup = avg_pandas_time / avg_spark_time if avg_spark_time > 0 else 0
        
        # Résultats
        result = {
            'operation': operation_name,
            'data_size': data_size,
            'spark_time': round(avg_spark_time, 3),
            'pandas_time': round(avg_pandas_time, 3),
            'speedup': round(speedup, 2),
            'winner': 'Spark' if avg_spark_time < avg_pandas_time else 'Pandas'
        }
        
        self.results.append(result)
        
        # Afficher
        logger.info(f"\n  🚀 Spark:  {avg_spark_time:.3f}s")
        logger.info(f"  🐼 Pandas: {avg_pandas_time:.3f}s")
        logger.info(f"  📈 Speedup: {speedup:.2f}x")
        logger.info(f"  🏆 Winner: {result['winner']}")
        
        return result
    
    def benchmark_filter(self, spark_df):
        """Benchmark opération de filtrage"""
        
        def spark_filter(df):
            return df.filter(col('trip_distance') > 5.0)
        
        def pandas_filter(df):
            return df[df['trip_distance'] > 5.0]
        
        return self.benchmark_operation(
            spark_df, 
            'Filter (distance > 5)', 
            spark_filter, 
            pandas_filter
        )
    
    def benchmark_groupby(self, spark_df):
        """Benchmark opération GroupBy + Aggregation"""
        
        def spark_groupby(df):
            return df.groupBy('passenger_count').agg(
                avg('total_amount').alias('avg_amount'),
                count('*').alias('count')
            )
        
        def pandas_groupby(df):
            return df.groupby('passenger_count').agg({
                'total_amount': 'mean',
                'trip_distance': 'count'
            })
        
        return self.benchmark_operation(
            spark_df,
            'GroupBy + Aggregation',
            spark_groupby,
            pandas_groupby
        )
    
    def benchmark_sorting(self, spark_df):
        """Benchmark opération de tri"""
        
        def spark_sort(df):
            return df.orderBy(col('total_amount').desc())
        
        def pandas_sort(df):
            return df.sort_values('total_amount', ascending=False)
        
        return self.benchmark_operation(
            spark_df,
            'Sorting (by amount)',
            spark_sort,
            pandas_sort
        )
    
    def benchmark_multiple_filters(self, spark_df):
        """Benchmark filtres multiples"""
        
        def spark_multi_filter(df):
            return df.filter(
                (col('trip_distance') > 2.0) &
                (col('passenger_count') <= 4) &
                (col('total_amount') > 10)
            )
        
        def pandas_multi_filter(df):
            return df[
                (df['trip_distance'] > 2.0) &
                (df['passenger_count'] <= 4) &
                (df['total_amount'] > 10)
            ]
        
        return self.benchmark_operation(
            spark_df,
            'Multiple Filters',
            spark_multi_filter,
            pandas_multi_filter
        )
    
    def benchmark_aggregations(self, spark_df):
        """Benchmark agrégations statistiques"""
        
        def spark_agg(df):
            return df.select(
                avg('trip_distance').alias('avg_dist'),
                avg('total_amount').alias('avg_amount'),
                spark_sum('total_amount').alias('total_revenue')
            )
        
        def pandas_agg(df):
            return {
                'avg_dist': df['trip_distance'].mean(),
                'avg_amount': df['total_amount'].mean(),
                'total_revenue': df['total_amount'].sum()
            }
        
        return self.benchmark_operation(
            spark_df,
            'Statistical Aggregations',
            spark_agg,
            pandas_agg
        )
    
    def run_all_benchmarks(self, spark_df):
        """
        Exécute tous les benchmarks
        
        Args:
            spark_df: DataFrame Spark
        
        Returns:
            Liste des résultats
        """
        logger.info("\n" + "="*70)
        logger.info("🏁 DÉBUT DES BENCHMARKS SPARK VS PANDAS")
        logger.info("="*70)
        
        data_size = spark_df.count()
        logger.info(f"\n📊 Taille du dataset: {data_size:,} lignes\n")
        
        # Exécuter tous les benchmarks
        self.benchmark_filter(spark_df)
        self.benchmark_groupby(spark_df)
        self.benchmark_sorting(spark_df)
        self.benchmark_multiple_filters(spark_df)
        self.benchmark_aggregations(spark_df)
        
        # Résumé
        self.print_summary()
        
        return self.results
    
    def print_summary(self):
        """Affiche un résumé des benchmarks"""
        logger.info("\n" + "="*70)
        logger.info("📊 RÉSUMÉ DES BENCHMARKS")
        logger.info("="*70 + "\n")
        
        # Tableau récapitulatif
        logger.info(f"{'Opération':<30} {'Spark (s)':>12} {'Pandas (s)':>12} {'Speedup':>10} {'Winner':>10}")
        logger.info("─" * 80)
        
        for result in self.results:
            logger.info(
                f"{result['operation']:<30} "
                f"{result['spark_time']:>12.3f} "
                f"{result['pandas_time']:>12.3f} "
                f"{result['speedup']:>10.2f}x "
                f"{result['winner']:>10}"
            )
        
        # Statistiques globales
        spark_wins = sum(1 for r in self.results if r['winner'] == 'Spark')
        pandas_wins = sum(1 for r in self.results if r['winner'] == 'Pandas')
        avg_speedup = sum(r['speedup'] for r in self.results) / len(self.results)
        
        logger.info("\n" + "─" * 80)
        logger.info(f"🚀 Spark gagne:  {spark_wins} opérations")
        logger.info(f"🐼 Pandas gagne: {pandas_wins} opérations")
        logger.info(f"📈 Speedup moyen: {avg_speedup:.2f}x")
        
        # Recommandation
        logger.info("\n💡 RECOMMANDATIONS:")
        if spark_wins > pandas_wins:
            logger.info("  ✅ Spark est globalement plus performant sur ce dataset")
            logger.info("  → Idéal pour des données > 1M lignes")
        else:
            logger.info("  ✅ Pandas est plus performant pour ce volume de données")
            logger.info("  → Considérer Spark pour des volumes plus importants")
    
    def visualize_results(self, output_path='output/benchmark_comparison.png'):
        """
        Crée des visualisations des résultats
        
        Args:
            output_path: Chemin de sauvegarde du graphique
        """
        if not self.results:
            logger.warning("⚠️ Aucun résultat à visualiser")
            return
        
        logger.info(f"\n📊 Création des visualisations...")
        
        # Préparer les données
        operations = [r['operation'] for r in self.results]
        spark_times = [r['spark_time'] for r in self.results]
        pandas_times = [r['pandas_time'] for r in self.results]
        
        # Créer la figure avec 2 subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Graphique 1: Comparaison des temps
        x = range(len(operations))
        width = 0.35
        
        ax1.bar([i - width/2 for i in x], spark_times, width, label='Spark', color='#FF6B35')
        ax1.bar([i + width/2 for i in x], pandas_times, width, label='Pandas', color='#004E89')
        
        ax1.set_xlabel('Opérations', fontsize=12)
        ax1.set_ylabel('Temps (secondes)', fontsize=12)
        ax1.set_title('Spark vs Pandas - Temps d\'exécution', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(operations, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # Graphique 2: Speedup
        speedups = [r['speedup'] for r in self.results]
        colors = ['#00B894' if s > 1 else '#D63031' for s in speedups]
        
        ax2.barh(operations, speedups, color=colors)
        ax2.axvline(x=1, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_xlabel('Speedup (Pandas/Spark)', fontsize=12)
        ax2.set_title('Speedup Factor (>1 = Spark plus rapide)', fontsize=14, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Graphique sauvegardé: {output_path}")
        
        return fig
    
    def memory_comparison(self, spark_df):
        """
        Compare l'utilisation mémoire Spark vs Pandas
        
        Args:
            spark_df: DataFrame Spark
        """
        logger.info("\n" + "="*60)
        logger.info("💾 COMPARAISON MÉMOIRE")
        logger.info("="*60 + "\n")
        
        # Taille du DataFrame Spark (estimation)
        spark_partitions = spark_df.rdd.getNumPartitions()
        logger.info(f"🚀 Spark:")
        logger.info(f"  - Nombre de partitions: {spark_partitions}")
        logger.info(f"  - Traitement distribué: ✅")
        logger.info(f"  - Lazy evaluation: ✅")
        
        # Convertir en Pandas et mesurer
        logger.info(f"\n🐼 Pandas:")
        logger.info(f"  - Conversion en cours...")
        
        import sys
        pandas_df = spark_df.toPandas()
        memory_usage_mb = pandas_df.memory_usage(deep=True).sum() / (1024 ** 2)
        
        logger.info(f"  - Utilisation mémoire: {memory_usage_mb:.2f} MB")
        logger.info(f"  - Chargement complet en RAM: ⚠️")
        
        logger.info(f"\n💡 INSIGHTS:")
        logger.info(f"  - Spark: idéal pour données > RAM disponible")
        logger.info(f"  - Pandas: rapide si les données tiennent en mémoire")


def main():
    """Exécution des benchmarks"""
    from data_loader import SparkDataLoader
    from data_processing import SparkDataProcessor
    from config import DATA_URLS
    
    loader = SparkDataLoader()
    processor = SparkDataProcessor()
    benchmark = SparkVsPandasBenchmark()
    
    try:
        # Charger et préparer les données
        logger.info("📥 Chargement des données...")
        df = loader.load_data_from_url(DATA_URLS["sample"])
        
        logger.info("🔧 Préparation des données...")
        df_clean, _ = processor.apply_transformations(df)
        
        # Prendre un échantillon pour les benchmarks (pour que pandas puisse gérer)
        sample_size = 100000
        logger.info(f"\n📊 Échantillon pour benchmark: {sample_size:,} lignes")
        df_sample = df_clean.limit(sample_size)
        
        # Exécuter les benchmarks
        results = benchmark.run_all_benchmarks(df_sample)
        
        # Comparaison mémoire
        benchmark.memory_comparison(df_sample)
        
        # Visualiser les résultats
        benchmark.visualize_results()
        
    finally:
        loader.stop()


if __name__ == "__main__":
    main()
