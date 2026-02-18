"""
Personnage: NUMPY - Le Sage Mathématique
Rôle: Préparer les données pour les modèles avec des calculs rapides et précis
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

class DataPreprocessor:  # <-- ASSUREZ-VOUS QUE CE NOM EST EXACTEMENT CELUI-CI
    """
    NUMPY transforme les données brutes en trésors mathématiques exploitables
    """
    
    def __init__(self):
        self.scaler_X = MinMaxScaler(feature_range=(-1, 1))
        self.scaler_y = MinMaxScaler(feature_range=(-1, 1))
        self.feature_names = None
        print("🧮 NUMPY: Prêt pour les calculs rapides comme l'éclair")
    
    def prepare_sequences(self, data, target_col='Close', window_size=60, horizon=30):
        """
        Crée des séquences pour l'apprentissage (essentielles pour LSTM)
        """
        print(f"🔢 NUMPY: Calcul des séquences (fenêtre={window_size}, horizon={horizon})...")
        
        # Sélection des features
        feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'SMA_50']
        available_cols = [col for col in feature_cols if col in data.columns]
        
        self.feature_names = available_cols
        X_data = data[available_cols].values
        
        # Normalisation
        X_scaled = self.scaler_X.fit_transform(X_data)
        
        # Création des séquences
        X_sequences = []
        y_sequences = []
        
        target_idx = available_cols.index(target_col)
        
        for i in range(len(X_scaled) - window_size - horizon):
            X_sequences.append(X_scaled[i:i+window_size])
            y_sequences.append(X_scaled[i+window_size:i+window_size+horizon, target_idx])
        
        X_sequences = np.array(X_sequences)
        y_sequences = np.array(y_sequences)
        
        print(f"✅ NUMPY: {len(X_sequences)} séquences créées - Forme X: {X_sequences.shape}, y: {y_sequences.shape}")
        
        return X_sequences, y_sequences
    
    def split_data(self, X, y, train_ratio=0.8):
        """
        Sépare les données en ensembles d'entraînement et de test
        """
        split_idx = int(len(X) * train_ratio)
        
        X_train = X[:split_idx]
        y_train = y[:split_idx]
        X_test = X[split_idx:]
        y_test = y[split_idx:]
        
        print(f"📊 NUMPY: Entraînement: {len(X_train)} séquences, Test: {len(X_test)} séquences")
        
        return X_train, y_train, X_test, y_test
    
    def prepare_for_gan(self, data, seq_length=30):
        """
        Prépare les données spécifiquement pour le GAN
        """
        # Calcul des retours logarithmiques
        log_returns = np.log(data['Close'] / data['Close'].shift(1)).dropna().values
        
        # Normalisation pour le GAN
        scaler_gan = StandardScaler()
        returns_scaled = scaler_gan.fit_transform(log_returns.reshape(-1, 1)).flatten()
        
        # Création de séquences pour le GAN
        gan_sequences = []
        for i in range(len(returns_scaled) - seq_length):
            gan_sequences.append(returns_scaled[i:i+seq_length])
        
        gan_sequences = np.array(gan_sequences)
        gan_sequences = gan_sequences.reshape(gan_sequences.shape[0], gan_sequences.shape[1], 1)
        
        print(f"🎲 NUMPY: {len(gan_sequences)} séquences préparées pour le GAN")
        
        return gan_sequences, scaler_gan
    
    def save_scalers(self, path='outputs/'):
        """
        Sauvegarde les scalers pour la prédiction future
        """
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.scaler_X, f'{path}/scaler_X.pkl')
        joblib.dump(self.scaler_y, f'{path}/scaler_y.pkl')
        print("💾 NUMPY: Scaleurs sauvegardés")