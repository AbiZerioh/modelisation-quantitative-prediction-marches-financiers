"""
Personnage: PANDAS - Le Maître Organisateur
Rôle: Télécharger et organiser les données historiques de Starbucks depuis Wall Street
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

class DataFetcher:
    """
    PANDAS organise les données financières avec une précision méticuleuse
    """
    
    def __init__(self, ticker="SBUX"):
        self.ticker = ticker
        self.data = None
        print(f"📊 PANDAS: Prêt à organiser les données pour {ticker}")
    
    def fetch_historical_data(self, start_date="2020-01-01", end_date="2026-12-31"):
        """
        Télécharge les données historiques depuis Yahoo Finance (Wall Street)
        """
        print(f"🔍 PANDAS: Recherche des données Wall Street pour {self.ticker}...")
        
        try:
            # Téléchargement des données via yfinance (source Wall Street)
            stock = yf.Ticker(self.ticker)
            self.data = stock.history(start=start_date, end=end_date)
            
            if self.data.empty:
                print("⚠️ PANDAS: Aucune donnée trouvée, utilisation de données simulées")
                self._generate_sample_data(start_date, end_date)
            else:
                print(f"✅ PANDAS: {len(self.data)} jours de données organisés avec succès")
                
            # Ajout de features temporelles
            self._add_temporal_features()
            
            return self.data
            
        except Exception as e:
            print(f"❌ PANDAS: Erreur - {e}")
            self._generate_sample_data(start_date, end_date)
            return self.data
    
    def _add_temporal_features(self):
        """
        Enrichit les données avec des caractéristiques temporelles
        """
        self.data['Day'] = self.data.index.day
        self.data['Month'] = self.data.index.month
        self.data['Year'] = self.data.index.year
        self.data['DayOfWeek'] = self.data.index.dayofweek
        self.data['Quarter'] = self.data.index.quarter
        
        # Indicateurs techniques simples
        self.data['SMA_20'] = self.data['Close'].rolling(window=20).mean()  # Moyenne mobile 20 jours
        self.data['SMA_50'] = self.data['Close'].rolling(window=50).mean()  # Moyenne mobile 50 jours
        self.data['Returns'] = self.data['Close'].pct_change()  # Retours journaliers
        self.data['Volatility'] = self.data['Returns'].rolling(window=20).std()  # Volatilité
        
        print("✨ PANDAS: Features temporelles ajoutées avec élégance")
    
    def _generate_sample_data(self, start_date, end_date):
        """
        Génère des données simulées basées sur les caractéristiques réelles de Starbucks
        """
        print("🔄 PANDAS: Génération de données d'exemple représentatives")
        
        dates = pd.date_range(start=start_date, end=end_date, freq='B')
        n_days = len(dates)
        
        # Prix initial réaliste (environ le prix actuel de Starbucks)
        base_price = 95.0
        
        # Tendance long terme (croissance modérée)
        trend = np.linspace(0, 30, n_days) * 0.3
        
        # Composante saisonnière
        seasonal = 10 * np.sin(np.linspace(0, 8*np.pi, n_days))
        
        # Bruit aléatoire (volatilité)
        np.random.seed(42)
        noise = np.random.randn(n_days) * 5
        
        # Prix simulés
        prices = base_price + trend + seasonal + noise
        prices = np.maximum(prices, 50)  # Prix minimum réaliste
        
        # Création du DataFrame
        self.data = pd.DataFrame({
            'Open': prices * np.random.uniform(0.98, 1.02, n_days),
            'High': prices * np.random.uniform(1.01, 1.05, n_days),
            'Low': prices * np.random.uniform(0.95, 0.99, n_days),
            'Close': prices,
            'Volume': np.random.randint(5000000, 25000000, n_days)
        }, index=dates)
        
        print("✅ PANDAS: Données simulées générées avec réalisme")


# Test indépendant
if __name__ == "__main__":
    fetcher = DataFetcher()
    data = fetcher.fetch_historical_data()
    print(data.head())