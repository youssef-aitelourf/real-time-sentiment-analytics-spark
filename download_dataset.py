#!/usr/bin/env python3
"""
Script de téléchargement automatique de datasets
Supporte : Sentiment140, Twitter Airline, et autres
"""
import requests
import zipfile
import os
import sys
from pathlib import Path

# Chemins
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url, destination, description="Téléchargement"):
    """Télécharge un fichier avec barre de progression"""
    print(f"📥 {description}...")
    print(f"   URL: {url}")
    print(f"   Destination: {destination}")
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(destination, 'wb') as file:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    file.write(chunk)
                    downloaded += len(chunk)
                    # Afficher la progression tous les 10 MB
                    if downloaded % (10 * 1024 * 1024) == 0:
                        mb = downloaded / (1024 * 1024)
                        print(f"   Téléchargé: {mb:.1f} MB...", end='\r')
        
        print(f"\n✅ Téléchargé: {destination}")
        print(f"   Taille: {os.path.getsize(destination) / (1024**2):.1f} MB")
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {str(e)}")
        return False


def download_sentiment140():
    """
    Télécharge le dataset Sentiment140 (1.6M tweets)
    Source: Stanford University
    """
    print("\n" + "="*60)
    print("📊 DATASET: Sentiment140 (1.6M tweets)")
    print("="*60 + "\n")
    
    # URL du dataset (miroir car le site officiel peut être lent)
    urls = [
        # Option 1: Lien direct Kaggle (nécessite compte)
        "http://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip",
        # Option 2: Miroir alternatif
        "https://nyc3.digitaloceanspaces.com/ml-files-distro/v1/sentiment-analysis-is-bad/data/training.1600000.processed.noemoticon.csv.zip"
    ]
    
    zip_path = DATA_DIR / "sentiment140.zip"
    csv_path = DATA_DIR / "sentiment140.csv"
    
    # Vérifier si déjà téléchargé
    if csv_path.exists():
        print(f"✅ Dataset déjà présent: {csv_path}")
        print(f"   Taille: {csv_path.stat().st_size / (1024**2):.1f} MB")
        return str(csv_path)
    
    # Essayer les URLs
    print("🔍 Tentative de téléchargement...")
    success = False
    
    for i, url in enumerate(urls, 1):
        print(f"\n📡 Tentative {i}/{len(urls)}...")
        if download_file(url, zip_path, "Téléchargement Sentiment140"):
            success = True
            break
    
    if not success:
        print("\n❌ Échec du téléchargement automatique")
        print("\n💡 Solution manuelle:")
        print("   1. Aller sur: http://help.sentiment140.com/for-students")
        print("   2. Télécharger 'training.1600000.processed.noemoticon.csv'")
        print(f"   3. Placer dans: {DATA_DIR}/")
        print("   4. Renommer en: sentiment140.csv")
        return None
    
    # Décompresser
    print("\n📦 Décompression...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Extraire le fichier CSV
            csv_file = [f for f in zip_ref.namelist() if f.endswith('.csv')][0]
            zip_ref.extract(csv_file, DATA_DIR)
            
            # Renommer
            extracted_path = DATA_DIR / csv_file
            extracted_path.rename(csv_path)
        
        # Supprimer le zip
        zip_path.unlink()
        
        print(f"✅ Dataset prêt: {csv_path}")
        print(f"   Taille: {csv_path.stat().st_size / (1024**2):.1f} MB")
        print(f"   Lignes: ~1,600,000 tweets")
        
        return str(csv_path)
        
    except Exception as e:
        print(f"❌ Erreur lors de la décompression: {str(e)}")
        return None


def download_twitter_airline():
    """
    Télécharge le dataset Twitter US Airline Sentiment (14K tweets)
    Source: Kaggle (accessible directement via URL)
    """
    print("\n" + "="*60)
    print("📊 DATASET: Twitter US Airline Sentiment (14K tweets)")
    print("="*60 + "\n")
    
    url = "https://raw.githubusercontent.com/kolaveridi/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv"
    csv_path = DATA_DIR / "twitter_airline.csv"
    
    # Vérifier si déjà téléchargé
    if csv_path.exists():
        print(f"✅ Dataset déjà présent: {csv_path}")
        return str(csv_path)
    
    # Télécharger
    if download_file(url, csv_path, "Téléchargement Twitter Airline"):
        print(f"✅ Dataset prêt: {csv_path}")
        print(f"   Lignes: ~14,000 tweets")
        return str(csv_path)
    else:
        return None


def show_menu():
    """Affiche le menu de sélection"""
    print("\n" + "="*60)
    print("🎯 TÉLÉCHARGEMENT DE DATASETS POUR SENTIMENT ANALYSIS")
    print("="*60 + "\n")
    
    print("Datasets disponibles:\n")
    print("1. Sentiment140 (1.6M tweets) ⭐ RECOMMANDÉ")
    print("   - 1,600,000 tweets réels")
    print("   - Sentiment: négatif (0) / positif (4)")
    print("   - Taille: ~240 MB")
    print("   - Source: Stanford University")
    print()
    print("2. Twitter US Airline Sentiment (14K tweets)")
    print("   - 14,640 tweets sur les compagnies aériennes")
    print("   - Sentiment: négatif / neutre / positif")
    print("   - Taille: ~3 MB")
    print("   - Source: Kaggle")
    print()
    print("3. Les deux datasets")
    print()
    print("0. Quitter")
    print()


def main():
    """Programme principal"""
    show_menu()
    
    choice = input("Votre choix (1-3, 0 pour quitter): ").strip()
    
    if choice == "0":
        print("👋 Au revoir!")
        sys.exit(0)
    
    elif choice == "1":
        dataset_path = download_sentiment140()
        if dataset_path:
            print("\n" + "="*60)
            print("✅ SUCCÈS!")
            print("="*60)
            print(f"\n📁 Dataset téléchargé: {dataset_path}")
            print("\n🚀 Prochaine étape:")
            print("   cd src")
            print("   python main_pipeline.py")
            print("\n💡 Le pipeline utilisera automatiquement ce dataset")
    
    elif choice == "2":
        dataset_path = download_twitter_airline()
        if dataset_path:
            print("\n" + "="*60)
            print("✅ SUCCÈS!")
            print("="*60)
            print(f"\n📁 Dataset téléchargé: {dataset_path}")
            print("\n🚀 Prochaine étape:")
            print("   Modifier src/main_pipeline.py ligne 38")
            print("   df = loader.load_csv('data/raw/twitter_airline.csv')")
    
    elif choice == "3":
        print("\n📥 Téléchargement des deux datasets...")
        download_sentiment140()
        download_twitter_airline()
        
        print("\n" + "="*60)
        print("✅ SUCCÈS!")
        print("="*60)
        print(f"\n📁 Datasets téléchargés dans: {DATA_DIR}/")
        print("   - sentiment140.csv (1.6M tweets)")
        print("   - twitter_airline.csv (14K tweets)")
    
    else:
        print("❌ Choix invalide!")


if __name__ == "__main__":
    main()
