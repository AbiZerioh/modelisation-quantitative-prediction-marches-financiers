"""
Personnage: LSTM - L'Ancien Historien
Rôle: Capturer les dépendances temporelles et se souvenir des patterns importants
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np

class LSTMPredictor:
    """
    LSTM se souvient de tout - des tendances d'hier aux cycles de l'année dernière
    """
    
    def __init__(self, input_shape, horizon=30):
        self.input_shape = input_shape
        self.horizon = horizon
        self.model = None
        self.history = None
        print("🧠 LSTM: Mémoire éternelle activée - Je me souviendrai de chaque tendance")
    
    def build_model(self, lstm_units=[128, 64], dropout_rate=0.2):
        """
        Construit l'architecture LSTM avec mémoire bidirectionnelle
        """
        model = Sequential()
        
        # Première couche LSTM avec return sequences pour la stack
        model.add(Bidirectional(
            LSTM(lstm_units[0], return_sequences=True),
            input_shape=self.input_shape
        ))
        model.add(Dropout(dropout_rate))
        
        # Deuxième couche LSTM
        model.add(Bidirectional(LSTM(lstm_units[1])))
        model.add(Dropout(dropout_rate))
        
        # Couches denses finales
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(dropout_rate/2))
        model.add(Dense(32, activation='relu'))
        model.add(Dense(self.horizon))
        
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        self.model = model
        print("🏗️ LSTM: Architecture construite avec mémoire bidirectionnelle")
        print(model.summary())
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """
        Entraîne le modèle avec early stopping
        """
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        print("📚 LSTM: Début de l'apprentissage historique...")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("✅ LSTM: Apprentissage terminé - Patterns mémorisés")
        
        return self.history
    
    def predict_future(self, last_sequence, n_steps=252*3):  # 3 ans de trading
        """
        Prédit les prix futurs en utilisant la mémoire des patterns
        """
        predictions = []
        current_sequence = last_sequence.copy()
        
        print(f"🔮 LSTM: Prédiction sur {n_steps} jours ouvrés (environ 3 ans)...")
        
        for i in range(n_steps):
            # Prédire le prochain horizon
            next_pred = self.model.predict(current_sequence[np.newaxis, :, :], verbose=0)
            
            # Stocker la première valeur de la prédiction
            predictions.append(next_pred[0, 0])
            
            # Mettre à jour la séquence pour la prochaine prédiction
            new_row = current_sequence[-1, :].copy()
            # Mettre à jour la feature Close avec la prédiction
            # (hypothèse simplifiée - en réalité il faudrait mettre à jour toutes les features)
            current_sequence = np.roll(current_sequence, -1, axis=0)
            current_sequence[-1, :] = new_row
        
        return np.array(predictions)