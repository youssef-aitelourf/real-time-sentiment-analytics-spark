"""
Visualisations pour Social Media Analytics
Graphiques de sentiment, word clouds, trends temporels
"""
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import pandas as pd
from collections import Counter
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class SocialMediaVisualizer:
    """Classe pour visualisations de données social media"""
    
    def __init__(self, output_dir='output'):
        """
        Initialise le visualizer
        
        Args:
            output_dir: Dossier de sauvegarde des graphiques
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
    
    def plot_sentiment_distribution(self, df_pandas, save=True):
        """
        Graphique de distribution des sentiments
        
        Args:
            df_pandas: DataFrame pandas avec colonne sentiment_label
            save: Sauvegarder le graphique
        """
        logger.info("📊 Création du graphique de distribution des sentiments...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Graphique 1: Bar chart
        sentiment_counts = df_pandas['sentiment_label'].value_counts()
        colors = {'positive': '#00B894', 'neutral': '#FDCB6E', 'negative': '#D63031'}
        bar_colors = [colors.get(s, '#74B9FF') for s in sentiment_counts.index]
        
        ax1.bar(sentiment_counts.index, sentiment_counts.values, color=bar_colors, alpha=0.8)
        ax1.set_title('Distribution des Sentiments', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Sentiment')
        ax1.set_ylabel('Nombre de posts')
        ax1.grid(axis='y', alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for i, v in enumerate(sentiment_counts.values):
            ax1.text(i, v, f'{v:,}', ha='center', va='bottom')
        
        # Graphique 2: Pie chart
        ax2.pie(sentiment_counts.values, labels=sentiment_counts.index, 
                colors=bar_colors, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Proportion des Sentiments', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            path = self.output_dir / 'sentiment_distribution.png'
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"✅ Sauvegardé: {path}")
        
        return fig
    
    def plot_temporal_trends(self, df_pandas, save=True):
        """
        Graphique des tendances temporelles
        
        Args:
            df_pandas: DataFrame avec timestamp et sentiment
            save: Sauvegarder
        """
        logger.info("📈 Création des tendances temporelles...")
        
        if 'timestamp' not in df_pandas.columns:
            logger.warning("⚠️ Colonne timestamp manquante")
            return None
        
        # Convertir timestamp si nécessaire
        df_pandas['timestamp'] = pd.to_datetime(df_pandas['timestamp'])
        df_pandas['hour'] = df_pandas['timestamp'].dt.hour
        df_pandas['date'] = df_pandas['timestamp'].dt.date
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Graphique 1: Activité par heure
        hourly_counts = df_pandas.groupby('hour').size()
        ax1.plot(hourly_counts.index, hourly_counts.values, marker='o', 
                linewidth=2, color='#0984E3', markersize=6)
        ax1.fill_between(hourly_counts.index, hourly_counts.values, alpha=0.3, color='#0984E3')
        ax1.set_title('Activité par Heure de la Journée', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Heure')
        ax1.set_ylabel('Nombre de posts')
        ax1.set_xticks(range(0, 24))
        ax1.grid(alpha=0.3)
        
        # Graphique 2: Sentiment par heure
        sentiment_by_hour = df_pandas.groupby(['hour', 'sentiment_label']).size().unstack(fill_value=0)
        sentiment_by_hour.plot(kind='area', stacked=True, ax=ax2, alpha=0.7,
                              color=['#D63031', '#FDCB6E', '#00B894'])
        ax2.set_title('Distribution du Sentiment par Heure', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Heure')
        ax2.set_ylabel('Nombre de posts')
        ax2.set_xticks(range(0, 24))
        ax2.legend(title='Sentiment')
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            path = self.output_dir / 'temporal_trends.png'
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"✅ Sauvegardé: {path}")
        
        return fig
    
    def create_wordcloud(self, text_list, sentiment='all', save=True):
        """
        Crée un word cloud
        
        Args:
            text_list: Liste de textes (tokens ou texte complet)
            sentiment: Filtrer par sentiment ('positive', 'negative', 'all')
            save: Sauvegarder
        """
        logger.info(f"☁️ Création du word cloud ({sentiment})...")
        
        # Combiner tous les textes
        all_text = ' '.join([str(t) for t in text_list if t])
        
        # Paramètres du word cloud
        wordcloud = WordCloud(
            width=1200,
            height=600,
            background_color='white',
            colormap='viridis',
            max_words=100,
            relative_scaling=0.5,
            min_font_size=10
        ).generate(all_text)
        
        fig, ax = plt.subplots(figsize=(15, 8))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(f'Word Cloud - Sentiment: {sentiment.capitalize()}', 
                    fontsize=16, fontweight='bold', pad=20)
        
        if save:
            path = self.output_dir / f'wordcloud_{sentiment}.png'
            plt.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
            logger.info(f"✅ Sauvegardé: {path}")
        
        return fig
    
    def plot_topic_analysis(self, df_pandas, save=True):
        """
        Graphique d'analyse des topics
        
        Args:
            df_pandas: DataFrame avec topic et sentiment
            save: Sauvegarder
        """
        logger.info("🏷️  Création du graphique des topics...")
        
        if 'topic' not in df_pandas.columns:
            logger.warning("⚠️ Colonne topic manquante")
            return None
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Graphique 1: Distribution des topics
        topic_counts = df_pandas['topic'].value_counts()
        ax1.barh(topic_counts.index, topic_counts.values, color='#6C5CE7', alpha=0.8)
        ax1.set_title('Distribution des Topics', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Nombre de posts')
        ax1.grid(axis='x', alpha=0.3)
        
        # Ajouter les valeurs
        for i, v in enumerate(topic_counts.values):
            ax1.text(v, i, f' {v:,}', va='center')
        
        # Graphique 2: Sentiment par topic (stacked bar)
        topic_sentiment = pd.crosstab(df_pandas['topic'], df_pandas['sentiment_label'])
        topic_sentiment_pct = topic_sentiment.div(topic_sentiment.sum(axis=1), axis=0) * 100
        
        topic_sentiment_pct.plot(kind='barh', stacked=True, ax=ax2,
                                color=['#D63031', '#FDCB6E', '#00B894'], alpha=0.8)
        ax2.set_title('Distribution du Sentiment par Topic (%)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Pourcentage')
        ax2.legend(title='Sentiment', bbox_to_anchor=(1.05, 1))
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            path = self.output_dir / 'topic_analysis.png'
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"✅ Sauvegardé: {path}")
        
        return fig
    
    def plot_engagement_metrics(self, df_pandas, save=True):
        """
        Graphiques des métriques d'engagement
        
        Args:
            df_pandas: DataFrame avec retweet_count, favorite_count
            save: Sauvegarder
        """
        logger.info("📈 Création des graphiques d'engagement...")
        
        engagement_cols = [c for c in ['retweet_count', 'favorite_count'] 
                          if c in df_pandas.columns]
        
        if not engagement_cols:
            logger.warning("⚠️ Colonnes d'engagement manquantes")
            return None
        
        fig, axes = plt.subplots(1, len(engagement_cols), figsize=(14, 5))
        if len(engagement_cols) == 1:
            axes = [axes]
        
        for ax, col in zip(axes, engagement_cols):
            # Box plot par sentiment
            df_pandas.boxplot(column=col, by='sentiment_label', ax=ax)
            ax.set_title(f'{col.replace("_", " ").title()} par Sentiment', 
                        fontsize=12, fontweight='bold')
            ax.set_xlabel('Sentiment')
            ax.set_ylabel(col.replace('_', ' ').title())
            plt.sca(ax)
            plt.xticks(rotation=0)
        
        plt.suptitle('')  # Supprimer le titre auto
        plt.tight_layout()
        
        if save:
            path = self.output_dir / 'engagement_metrics.png'
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"✅ Sauvegardé: {path}")
        
        return fig
    
    def plot_ml_performance(self, metrics_dict, save=True):
        """
        Graphique de comparaison des modèles ML
        
        Args:
            metrics_dict: Dict avec résultats de plusieurs modèles
            save: Sauvegarder
        """
        logger.info("🤖 Création du graphique de performance ML...")
        
        # Préparer les données
        models = list(metrics_dict.keys())
        accuracy = [metrics_dict[m].get('accuracy', 0) for m in models]
        f1 = [metrics_dict[m].get('f1_score', 0) for m in models]
        precision = [metrics_dict[m].get('precision', 0) for m in models]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = range(len(models))
        width = 0.25
        
        ax.bar([i - width for i in x], accuracy, width, label='Accuracy', color='#0984E3', alpha=0.8)
        ax.bar(x, f1, width, label='F1-Score', color='#00B894', alpha=0.8)
        ax.bar([i + width for i in x], precision, width, label='Precision', color='#6C5CE7', alpha=0.8)
        
        ax.set_xlabel('Modèles', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Comparaison des Performances des Modèles ML', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', ' ').title() for m in models], rotation=15)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1])
        
        # Ajouter les valeurs
        for i, (a, f, p) in enumerate(zip(accuracy, f1, precision)):
            ax.text(i - width, a, f'{a:.3f}', ha='center', va='bottom', fontsize=9)
            ax.text(i, f, f'{f:.3f}', ha='center', va='bottom', fontsize=9)
            ax.text(i + width, p, f'{p:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save:
            path = self.output_dir / 'ml_performance.png'
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"✅ Sauvegardé: {path}")
        
        return fig
    
    def create_dashboard(self, df_pandas, save=True):
        """
        Crée un dashboard complet
        
        Args:
            df_pandas: DataFrame pandas complet
            save: Sauvegarder
        """
        logger.info("📊 Création du dashboard complet...")
        
        # Créer tous les graphiques
        self.plot_sentiment_distribution(df_pandas, save)
        
        if 'timestamp' in df_pandas.columns:
            self.plot_temporal_trends(df_pandas, save)
        
        if 'topic' in df_pandas.columns:
            self.plot_topic_analysis(df_pandas, save)
        
        if 'retweet_count' in df_pandas.columns or 'favorite_count' in df_pandas.columns:
            self.plot_engagement_metrics(df_pandas, save)
        
        # Word clouds par sentiment
        for sentiment in ['positive', 'negative', 'neutral']:
            sentiment_texts = df_pandas[df_pandas['sentiment_label'] == sentiment]['text'].tolist()
            if sentiment_texts:
                self.create_wordcloud(sentiment_texts, sentiment, save)
        
        logger.info("✅ Dashboard complet créé")


def main():
    """Exemple d'utilisation"""
    from data_loader_social import SocialMediaDataLoader
    from data_processing_nlp import NLPDataProcessor
    
    loader = SocialMediaDataLoader()
    processor = NLPDataProcessor()
    visualizer = SocialMediaVisualizer()
    
    try:
        # Charger et traiter
        logger.info("📥 Chargement...")
        df = loader.create_sample_dataset(num_samples=10000)
        
        logger.info("🔧 Preprocessing...")
        df_processed = processor.apply_full_pipeline(df)
        
        # Convertir en pandas pour visualisation
        logger.info("📊 Conversion pour visualisation...")
        df_pandas = df_processed.select(
            'text', 'sentiment_label', 'timestamp', 'topic',
            'retweet_count', 'favorite_count', 'word_count'
        ).toPandas()
        
        # Créer le dashboard
        visualizer.create_dashboard(df_pandas)
        
    finally:
        loader.stop()


if __name__ == "__main__":
    main()
