#!/bin/bash

# 🚀 Script de setup automatique pour le projet
# Big Data Social Media Analytics

echo "=================================================="
echo "🚀 Setup du Projet Big Data Social Media Analytics"
echo "=================================================="
echo ""

# Vérifier Python
echo "📋 Vérification de Python..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 n'est pas installé"
    echo "Installez Python 3.8+ depuis https://www.python.org/"
    exit 1
fi

python_version=$(python3 --version)
echo "✅ $python_version trouvé"

# Vérifier Java (requis par Spark)
echo ""
echo "📋 Vérification de Java..."
if ! command -v java &> /dev/null; then
    echo "⚠️  Java n'est pas installé (requis par Apache Spark)"
    echo ""
    echo "Installation recommandée:"
    echo "  - Mac:    brew install openjdk@11"
    echo "  - Ubuntu: sudo apt-get install openjdk-11-jdk"
    echo "  - Windows: Télécharger depuis https://adoptium.net/"
    echo ""
    read -p "Voulez-vous continuer quand même? (y/n) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    java_version=$(java -version 2>&1 | head -n 1)
    echo "✅ $java_version trouvé"
fi

# Créer l'environnement virtuel
echo ""
echo "📦 Création de l'environnement virtuel..."
if [ -d "venv" ]; then
    echo "⚠️  venv existe déjà, suppression..."
    rm -rf venv
fi

python3 -m venv venv
echo "✅ Environnement virtuel créé"

# Activer l'environnement
echo ""
echo "🔧 Activation de l'environnement..."
source venv/bin/activate

# Installer les dépendances
echo ""
echo "📥 Installation des dépendances..."
pip install --upgrade pip
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✅ Toutes les dépendances sont installées"
else
    echo "❌ Erreur lors de l'installation des dépendances"
    exit 1
fi

# Créer les dossiers nécessaires
echo ""
echo "📁 Création des dossiers..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p models
mkdir -p output
mkdir -p notebooks
echo "✅ Structure de dossiers créée"

# Test rapide
echo ""
echo "🧪 Test rapide de Spark..."
python3 -c "from pyspark.sql import SparkSession; spark = SparkSession.builder.appName('test').master('local[1]').getOrCreate(); print('✅ Spark fonctionne!'); spark.stop()" 2>/dev/null

if [ $? -eq 0 ]; then
    echo "✅ Apache Spark est opérationnel"
else
    echo "⚠️  Problème avec Spark, mais l'installation continue"
fi

# Résumé
echo ""
echo "=================================================="
echo "✅ INSTALLATION TERMINÉE"
echo "=================================================="
echo ""
echo "📚 Prochaines étapes:"
echo ""
echo "1. Activer l'environnement virtuel:"
echo "   source venv/bin/activate"
echo ""
echo "2. Tester le projet:"
echo "   cd src"
echo "   python data_loader_social.py"
echo ""
echo "3. Lancer le pipeline complet:"
echo "   python main_pipeline.py"
echo ""
echo "4. Consulter la documentation:"
echo "   - README.md : Documentation complète"
echo "   - QUICKSTART.md : Guide de démarrage rapide"
echo "   - PROJECT_STRUCTURE.md : Structure du projet"
echo ""
echo "=================================================="
echo "🎉 Bon coding!"
echo "=================================================="
