# Projet Starbucks 2029 - Prédiction par GAN + LSTM

![Version](https://img.shields.io/badge/version-2.0-blue)
![Python](https://img.shields.io/badge/python-3.8+-green)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.8+-orange)
![GAN](https://img.shields.io/badge/GAN-Generative%20Adversarial%20Network-red)
![LSTM](https://img.shields.io/badge/LSTM-Long%20Short%20Term%20Memory-purple)

## Table des Matières
1. [Présentation du Projet](#présentation-du-projet)
2. [Architecture du Système](#architecture-du-système)
3. [Technologies Utilisées](#technologies-utilisées)
4. [Fonctionnalités Principales](#fonctionnalités-principales)
5. [Structure du Projet](#structure-du-projet)
6. [Installation](#installation)
7. [Utilisation](#utilisation)
8. [Description des Modules](#description-des-modules)
9. [API des Modèles](#api-des-modèles)
10. [Résultats Attendus](#résultats-attendus)
11. [Métriques d'Évaluation](#métriques-dévaluation)
12. [Dépannage](#dépannage)
13. [Limitations et Améliorations](#limitations-et-améliorations)

---

## Présentation du Projet

Ce projet utilise une architecture **hybride GAN + LSTM** pour prédire le cours de l'action Starbucks (SBUX) pour l'année 2029. Il combine la puissance générative des **GANs** (Generative Adversarial Networks) pour créer des scénarios futurs plausibles avec la mémoire temporelle des **LSTM** (Long Short-Term Memory) pour capturer les dépendances à long terme.

### Objectifs
- Prédire le prix de l'action Starbucks pour 2029
- Générer 100+ scénarios futurs réalistes via GAN
- Capturer les patterns temporels via LSTM
- Visualiser les résultats de manière professionnelle
- Comparer les approches GAN vs LSTM

### Contexte
Ce projet a été développé dans le cadre d'un stage chez Orange, appliquant les concepts d'IA générative aux données financières, similaires à ceux utilisés pour les données réseau 5G/6G. Il démontre comment les techniques de génération de données synthétiques peuvent être transposées du domaine des télécommunications à la finance.

---

## Architecture du Système

### Vue d'ensemble
Le projet est organisé en trois grandes couches qui interagissent de manière séquentielle :

**1. Couche Données**
- Téléchargement des données historiques via l'API Yahoo Finance
- Nettoyage et validation des données brutes
- Calcul d'indicateurs techniques (moyennes mobiles, retours)

**2. Couche Modèles**
- Deux branches parallèles : LSTM pour la prédiction déterministe, GAN pour la génération stochastique
- Entraînement séparé puis fusion des résultats
- Sauvegarde des poids pour réutilisation

**3. Couche Visualisation**
- Génération de graphiques professionnels avec Seaborn
- Export des prédictions au format CSV
- Tableaux comparatifs des performances

### Flux de traitement

Le traitement des données suit un pipeline précis :

1. **Acquisition** : Les données sont téléchargées depuis Yahoo Finance pour la période 2020-2026
2. **Prétraitement** : Les données sont normalisées et transformées en séquences
3. **Branche LSTM** : Entraînement sur séquences de 60 jours pour prédire les 30 jours suivants
4. **Branche GAN** : Entraînement sur les retours journaliers pour générer des patterns réalistes
5. **Génération** : Production de 100 scénarios pour 2029
6. **Fusion** : Combinaison des prédictions LSTM et des scénarios GAN
7. **Visualisation** : Création de 5 graphiques d'analyse
8. **Export** : Sauvegarde des résultats et des modèles

---

## Technologies Utilisées

### Langages et Frameworks

| Technologie | Version | Utilisation |
|:------------|:--------|:------------|
| **Python** | 3.8+ | Langage principal |
| **TensorFlow/Keras** | 2.8+ | Construction des réseaux de neurones |
| **NumPy** | 1.21+ | Calculs numériques et algèbre linéaire |
| **Pandas** | 1.3+ | Manipulation des données structurées |
| **Matplotlib** | 3.5+ | Visualisation de base |
| **Seaborn** | 0.11+ | Visualisation avancée et esthétique |
| **Scikit-learn** | 1.0+ | Prétraitement et normalisation |
| **YFinance** | 0.1.70 | Interface avec l'API Yahoo Finance |
| **Joblib** | 1.1+ | Sauvegarde des scalers et modèles |
| **SciPy** | 1.7+ | Interpolation pour le redimensionnement |

### Modèles de Deep Learning

**GAN (Generative Adversarial Network)**
- **Générateur** : Transforme un bruit latent (100 dimensions) en séquences temporelles réalistes
  - Couches denses avec LeakyReLU et BatchNormalization
  - Couches convolutionnelles 1D pour capturer les patterns temporels
  - Activation Tanh en sortie pour des valeurs entre -1 et 1
  
- **Discriminateur** : Distingue les vraies séquences des fausses
  - Couches convolutionnelles 1D avec LeakyReLU
  - Dropout pour régularisation
  - Activation sigmoïde en sortie (probabilité)

**LSTM (Long Short-Term Memory)**
- Architecture bidirectionnelle pour capturer le contexte passé et futur
- 2 couches LSTM (128 et 64 unités)
- Dropout pour prévenir l'overfitting
- Couches denses finales pour la régression

---

## Fonctionnalités Principales

### 1. Acquisition de Données (Module DataFetcher)
- ✅ Téléchargement automatique via Yahoo Finance (2020-2026)
- ✅ Fallback avec données simulées réalistes si API indisponible
- ✅ Gestion des erreurs et des connexions
- ✅ Calcul automatique d'indicateurs techniques (SMA 20/50, Returns)
- ✅ Validation de l'intégrité des données

### 2. Prétraitement (Module DataPreprocessor)
- ✅ Normalisation MinMax pour LSTM (valeurs entre -1 et 1)
- ✅ StandardScaler pour GAN (moyenne 0, écart-type 1)
- ✅ Création de séquences temporelles par fenêtres glissantes
- ✅ Split automatique train/test/validation (80/10/10)
- ✅ Sauvegarde des scalers pour la prédiction inverse

### 3. Modèle GAN (Modules Generator, Discriminator, GAN)
- ✅ **Générateur**: Crée des données synthétiques à partir de bruit latent
- ✅ **Discriminateur**: Apprend à distinguer le vrai du faux
- ✅ **Entraînement adversaire**: 200+ époques d'amélioration continue
- ✅ **Équilibre dynamique**: Visualisation des pertes pour détecter la convergence
- ✅ **Génération de scénarios**: Production de 100 futurs possibles pour 2029

### 4. Modèle LSTM (Module LSTMPredictor)
- ✅ Architecture bidirectionnelle pour meilleure capture contextuelle
- ✅ Early stopping contre l'overfitting (patience de 15 époques)
- ✅ Réduction du learning rate à la plateau
- ✅ Prédiction séquentielle jour par jour avec mise à jour
- ✅ Horizon de prédiction configurable (défaut: 252 jours)

### 5. Visualisation (Module Visualizer)
- ✅ Graphique historique : Prix et volumes 2020-2026
- ✅ Courbes d'apprentissage GAN : Évolution des pertes
- ✅ Nuage de scénarios : 100 courbes superposées avec transparence
- ✅ Prédiction 2029 : Ligne principale avec intervalle de confiance à 95%
- ✅ Tableau comparatif : Statistiques descriptives
- ✅ Heatmap de corrélation : Relations entre features
- ✅ Distribution des retours : Histogramme avec KDE

### 6. Évaluation et Export
- ✅ Comparaison GAN vs LSTM vs Données réelles
- ✅ Métriques de dispersion et de confiance
- ✅ Intervalle de confiance calculé sur les scénarios GAN
- ✅ Export CSV des prédictions jour par jour
- ✅ Sauvegarde des poids des modèles au format H5
- ✅ Sauvegarde des scalers au format PKL


======================================================================
PROJET STARBUCKS 2029 - GAN + LSTM
======================================================================

ÉTAPE 1: Récupération des données
--------------------------------------------------
PANDAS: Prêt à organiser les données
Téléchargement des données SBUX...
1762 jours de données téléchargés
Indicateurs techniques ajoutés

ÉTAPE 2: Préparation des données
--------------------------------------------------
NUMPY: Prêt pour les calculs
Forme X LSTM: (1642, 60, 5), y: (1642, 30)
Séquences GAN: (1682, 30, 1)

ÉTAPE 3: Entraînement LSTM
--------------------------------------------------
LSTM: Architecture construite
Epoch 1/100 - loss: 0.0423 - mae: 0.1234 - val_loss: 0.0389
...
Epoch 47/100 - early stopping triggered

ÉTAPE 4: Construction du GAN
--------------------------------------------------
GÉNÉRATEUR: Architecture construite
DISCRIMINATEUR: Architecture construite
GAN: Modèle combiné construit

ÉTAPE 5: Entraînement GAN
--------------------------------------------------
Époque    0 | D loss: 0.6932 (acc: 50.2%) | G loss: 0.6954
Époque   50 | D loss: 0.5123 (acc: 79.1%) | G loss: 0.6842
Époque  100 | D loss: 0.4231 (acc: 84.3%) | G loss: 0.6543
Époque  150 | D loss: 0.3876 (acc: 87.2%) | G loss: 0.6321
Époque  200 | D loss: 0.3542 (acc: 89.1%) | G loss: 0.6123

ÉTAPE 6: Génération de scénarios
--------------------------------------------------
✅ 100 scénarios générés - Forme: (100, 252)

ÉTAPE 7: Visualisation
--------------------------------------------------
✅ Graphique historique sauvegardé
✅ Courbes d'apprentissage sauvegardées
✅ Scénarios GAN sauvegardés
✅ Prédiction 2029 sauvegardée
✅ Tableau comparatif sauvegardé

======================================================================
RÉSULTATS - PRÉDICTION STARBUCKS 2029
======================================================================

Prix de départ (janv 2029): $112.45
Prix final (déc 2029): $134.78
Variation annuelle: 19.9%

Statistiques GAN:
- Scénarios générés: 100
- Scénario optimiste: $145.32
- Scénario pessimiste: $98.67
- Dispersion: 0.0234

### Références
Articles scientifiques
Goodfellow et al. (2014) - "Generative Adversarial Networks"

Hochreiter & Schmidhuber (1997) - "Long Short-Term Memory"

Vaswani et al. (2017) - "Attention Is All You Need"

Documentation technique
TensorFlow Documentation

Keras API Reference

Yahoo Finance API

Seaborn Tutorial

Ressources financières
Yahoo Finance - SBUX

Investopedia - Technical Analysis