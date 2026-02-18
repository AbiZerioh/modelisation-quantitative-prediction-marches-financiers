"""
PROJET: Prédiction Action Starbucks 2029
Auteur: Les Gardiens des Données
"""

import numpy as np
import pandas as pd
import warnings
import sys
import os

# Ajouter le chemin du projet au PYTHONPATH
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings('ignore')

# Import des modules personnalisés avec gestion d'erreur
try:
    from src.data_fetcher import DataFetcher
    print("✅ DataFetcher importé avec succès")
except ImportError as e:
    print(f"❌ Erreur import DataFetcher: {e}")
    sys.exit(1)

try:
    from src.data_preprocessor import DataPreprocessor
    print("✅ DataPreprocessor importé avec succès")
except ImportError as e:
    print(f"❌ Erreur import DataPreprocessor: {e}")
    sys.exit(1)

try:
    from src.models.lstm_predictor import LSTMPredictor
    print("✅ LSTMPredictor importé avec succès")
except ImportError as e:
    print(f"❌ Erreur import LSTMPredictor: {e}")
    sys.exit(1)

try:
    from src.models.gan_lstm import GAN_LSTM
    print("✅ GAN_LSTM importé avec succès")
except ImportError as e:
    print(f"❌ Erreur import GAN_LSTM: {e}")
    sys.exit(1)

try:
    from src.visualization.visualizer import Visualizer
    print("✅ Visualizer importé avec succès")
except ImportError as e:
    print(f"❌ Erreur import Visualizer: {e}")
    sys.exit(1)

def main():
    print("="*70)
    print("🌟 PROJET STARBUCKS 2029 - LES GARDIENS DES DONNÉES EN ACTION 🌟")
    print("="*70)
    
    # Créer les dossiers nécessaires
    os.makedirs('outputs/figures', exist_ok=True)
    os.makedirs('outputs/model_weights', exist_ok=True)
    
    try:
        # --- PHASE 1: PANDAS ORGANISE LES DONNÉES ---
        print("\n📁 PHASE 1: PANDAS entre en scène")
        print("-"*50)
        
        fetcher = DataFetcher(ticker="SBUX")
        historical_data = fetcher.fetch_historical_data(
            start_date="2020-01-01",
            end_date="2026-12-31"
        )
        
        print(f"\n✅ Données chargées: {len(historical_data)} jours")
        print(historical_data[['Close', 'Volume']].head())
        
        # --- PHASE 2: NUMPY PRÉPARE LES DONNÉES ---
        print("\n🔢 PHASE 2: NUMPY applique sa magie mathématique")
        print("-"*50)
        
        preprocessor = DataPreprocessor()
        
        # Préparation pour LSTM
        X, y = preprocessor.prepare_sequences(historical_data, window_size=60, horizon=30)
        
        if len(X) == 0:
            print("❌ Pas assez de données pour créer des séquences")
            return
            
        X_train, y_train, X_test, y_test = preprocessor.split_data(X, y)
        
        # Préparation pour GAN
        gan_sequences, scaler_gan = preprocessor.prepare_for_gan(historical_data, seq_length=30)
        
        print(f"\n✅ Données préparées - X_train: {X_train.shape}, y_train: {y_train.shape}")
        print(f"✅ Séquences GAN: {gan_sequences.shape}")
        
        # Sauvegarde des scalers
        preprocessor.save_scalers()
        
        # --- PHASE 3: VISUALISATION INITIALE AVEC SEABORN ---
        print("\n🎨 PHASE 3: SEABORN crée les premières œuvres d'art")
        print("-"*50)
        
        visualizer = Visualizer()
        
        # Graphique historique
        visualizer.plot_historical_prices(historical_data)
        
        # Distribution des retours
        returns = historical_data['Close'].pct_change().dropna()
        if len(returns) > 0:
            visualizer.plot_return_distribution(returns)
        
        # Heatmap de corrélation
        visualizer.plot_correlation_heatmap(historical_data)
        
        # --- PHASE 4: LSTM APPREND LES PATTERNS HISTORIQUES ---
        print("\n🧠 PHASE 4: LSTM se souvient du passé")
        print("-"*50)
        
        lstm_model = LSTMPredictor(
            input_shape=(X_train.shape[1], X_train.shape[2]),
            horizon=30
        )
        
        lstm_model.build_model(lstm_units=[128, 64])
        
        # Séparation train/val
        val_size = max(1, int(0.2 * len(X_train)))
        X_val = X_train[-val_size:]
        y_val = y_train[-val_size:]
        X_train_final = X_train[:-val_size] if val_size < len(X_train) else X_train
        y_train_final = y_train[:-val_size] if val_size < len(y_train) else y_train
        
        history = lstm_model.train(
            X_train_final, y_train_final,
            X_val, y_val,
            epochs=20,  # Réduit pour test rapide
            batch_size=32
        )
        
        # --- PHASE 5: GAN GÉNÈRE DES SCÉNARIOS FUTURS ---
        print("\n⚔️ PHASE 5: GAN entre dans l'arène")
        print("-"*50)
        
        if len(gan_sequences) > 0:
            gan = GAN_LSTM(seq_length=30, n_features=1, latent_dim=100)
            gan.build_generator()
            gan.build_discriminator()
            gan.build_gan()
            
            # Entraînement léger pour l'exemple
            gan.train(gan_sequences, epochs=50, batch_size=32, save_interval=20)
            
            # Génération de scénarios pour 2029
            future_scenarios = gan.generate_future_scenarios(n_scenarios=10, n_days=252)
        else:
            print("⚠️ Pas assez de séquences pour le GAN")
            future_scenarios = np.array([])
        
        # Utiliser LSTM pour affiner les prédictions
        last_sequence = X[-1]  # Dernière séquence connue
        lstm_predictions = lstm_model.predict_future(last_sequence, n_steps=252)  # 1 an
        
        # Reconstruction simplifiée des prix
        dummy_features = np.zeros((len(lstm_predictions), preprocessor.scaler_X.scale_.shape[0]))
        # Attention: l'index 3 correspond à 'Close' - vérifiez votre feature_names
        close_idx = 3  # À ajuster selon votre feature_names
        dummy_features[:, close_idx] = lstm_predictions
        final_predictions = preprocessor.scaler_X.inverse_transform(dummy_features)[:, close_idx]
        
        # --- PHASE 6: SEABORN RÉVÈLE LE FUTUR ---
        print("\n🎨 PHASE 6: SEABORN dévoile le chef-d'œuvre final")
        print("-"*50)
        
        # Visualisation des prédictions
        visualizer.plot_predictions_2029(historical_data, final_predictions)
        
        # Boxplot mensuel
        visualizer.plot_monthly_boxplot(historical_data)
        
        # --- RÉSULTATS FINAUX ---
        print("\n" + "="*70)
        print("📊 RÉSULTATS - PRÉDICTION STARBUCKS 2029")
        print("="*70)
        
        # Statistiques des prédictions
        pred_min = np.min(final_predictions)
        pred_max = np.max(final_predictions)
        pred_mean = np.mean(final_predictions)
        pred_std = np.std(final_predictions)
        pred_final = final_predictions[-1]
        pred_first = final_predictions[0]
        pred_return = (pred_final / pred_first - 1) * 100 if pred_first != 0 else 0
        
        print(f"""
        📈 RÉSULTATS DE LA PRÉDICTION POUR 2029:
        
        Prix de départ (janv 2029): ${pred_first:.2f}
        Prix final (déc 2029): ${pred_final:.2f}
        Variation annuelle: {pred_return:.1f}%
        
        Range de prix:
          - Minimum: ${pred_min:.2f}
          - Maximum: ${pred_max:.2f}
          - Moyenne: ${pred_mean:.2f}
          - Volatilité: ${pred_std:.2f}
        """)
        
        if len(future_scenarios) > 0:
            print(f"Scénarios GAN: {future_scenarios.shape[0]} futurs alternatifs générés")
        
        # Sauvegarde des prédictions
        predictions_df = pd.DataFrame({
            'Date': pd.date_range(start="2029-01-01", periods=len(final_predictions), freq='B'),
            'Predicted_Close': final_predictions
        })
        predictions_df.to_csv('outputs/predictions_2029.csv', index=False)
        
        print("\n💾 Prédictions sauvegardées dans outputs/predictions_2029.csv")
        print("\n✨ Mission accomplie! Les Gardiens des Données ont parlé. ✨")
        
    except Exception as e:
        print(f"\n❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    results = main()