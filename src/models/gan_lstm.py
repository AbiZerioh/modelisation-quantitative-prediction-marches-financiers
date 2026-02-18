"""
Personnage: GAN - Le Guerrier Dual (Générateur vs Discriminateur)
Rôle: Créer des scénarios futurs réalistes et les évaluer
"""

import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, Input, Reshape, Flatten
from tensorflow.keras.layers import Conv1D, MaxPooling1D, UpSampling1D
from tensorflow.keras.optimizers import Adam
import numpy as np

class GAN_LSTM:
    """
    GAN combine la créativité du Générateur avec le jugement du Discriminateur
    """
    
    def __init__(self, seq_length=30, n_features=1, latent_dim=100):
        self.seq_length = seq_length
        self.n_features = n_features
        self.latent_dim = latent_dim
        
        self.generator = None
        self.discriminator = None
        self.gan = None
        
        self.generator_losses = []
        self.discriminator_losses = []
        
        print("⚔️ GAN: Le duel éternel commence - Générateur vs Discriminateur")
    
    def build_generator(self):
        """
        Le Générateur - Artiste créatif qui invente des données réalistes
        """
        model = Sequential(name="Generator")
        
        # Couche d'entrée (bruit aléatoire)
        model.add(Dense(128, activation='relu', input_dim=self.latent_dim))
        model.add(Dense(256, activation='relu'))
        
        # Reshape pour les couches 1D
        model.add(Dense(self.seq_length * 64, activation='relu'))
        model.add(Reshape((self.seq_length, 64)))
        
        # Couches Conv1D pour générer des séquences cohérentes
        model.add(Conv1D(128, kernel_size=5, padding='same', activation='relu'))
        model.add(UpSampling1D(size=2))
        model.add(Conv1D(64, kernel_size=5, padding='same', activation='relu'))
        
        # Ajuster la longueur si nécessaire
        current_length = self.seq_length * 2
        if current_length > self.seq_length:
            # Couche pour revenir à la longueur originale
            model.add(Conv1D(self.n_features, kernel_size=3, padding='same'))
            model.add(tf.keras.layers.Lambda(lambda x: x[:, :self.seq_length, :]))
        else:
            model.add(Conv1D(self.n_features, kernel_size=3, padding='same'))
        
        model.add(Reshape((self.seq_length, self.n_features)))
        
        self.generator = model
        print("🎨 GAN/Générateur: Créé - Prêt à inventer des futurs plausibles")
        
        return model
    
    def build_discriminator(self):
        """
        Le Discriminateur - Juge sévère qui distingue le vrai du faux
        """
        model = Sequential(name="Discriminator")
        
        # Entrée: séquences de prix
        model.add(Conv1D(64, kernel_size=5, strides=2, padding='same', 
                        input_shape=(self.seq_length, self.n_features)))
        model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
        model.add(Dropout(0.3))
        
        model.add(Conv1D(128, kernel_size=5, strides=2, padding='same'))
        model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
        model.add(Dropout(0.3))
        
        model.add(Flatten())
        model.add(Dense(256, activation='relu'))
        model.add(Dropout(0.4))
        model.add(Dense(128, activation='relu'))
        model.add(Dense(1, activation='sigmoid'))
        
        model.compile(
            optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.discriminator = model
        print("⚖️ GAN/Discriminateur: Créé - Rien ne lui échappe")
        
        return model
    
    def build_gan(self):
        """
        Combine Générateur et Discriminateur pour le duel
        """
        if self.generator is None:
            self.build_generator()
        
        if self.discriminator is None:
            self.build_discriminator()
        
        # Geler le discriminateur pendant l'entraînement du GAN
        self.discriminator.trainable = False
        
        # Entrée: bruit latent
        gan_input = Input(shape=(self.latent_dim,))
        
        # Générer des séquences
        generated_seqs = self.generator(gan_input)
        
        # Discriminateur évalue
        gan_output = self.discriminator(generated_seqs)
        
        self.gan = Model(gan_input, gan_output)
        self.gan.compile(
            optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
            loss='binary_crossentropy'
        )
        
        print("🤺 GAN: Le duel est prêt - Que le meilleur gagne!")
        
        return self.gan
    
    def train(self, X_real, epochs=1000, batch_size=32, save_interval=100):
        """
        Entraîne le GAN (le duel Générateur vs Discriminateur)
        """
        # Labels pour les données réelles et fausses
        real_labels = np.ones((batch_size, 1))
        fake_labels = np.zeros((batch_size, 1))
        
        for epoch in range(epochs):
            # --- ENTRAÎNEMENT DU DISCRIMINATEUR ---
            
            # Sélectionner un batch de données réelles
            idx = np.random.randint(0, X_real.shape[0], batch_size)
            real_seqs = X_real[idx]
            
            # Générer des séquences fausses
            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            fake_seqs = self.generator.predict(noise, verbose=0)
            
            # Entraîner le discriminateur sur les deux
            d_loss_real = self.discriminator.train_on_batch(real_seqs, real_labels)
            d_loss_fake = self.discriminator.train_on_batch(fake_seqs, fake_labels)
            d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
            
            # --- ENTRAÎNEMENT DU GÉNÉRATEUR ---
            
            # Tromper le discriminateur
            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            g_loss = self.gan.train_on_batch(noise, real_labels)
            
            # Enregistrer les pertes
            self.discriminator_losses.append(d_loss)
            self.generator_losses.append(g_loss)
            
            # Afficher la progression
            if epoch % save_interval == 0:
                print(f"⚔️ Époque {epoch}: [D loss: {d_loss[0]:.4f}, acc: {100*d_loss[1]:.1f}%] [G loss: {g_loss:.4f}]")
        
        print("🏆 GAN: Duel terminé - Le Générateur peut maintenant créer des données convaincantes")
    
    def generate_future_scenarios(self, n_scenarios=100, n_days=252*3):
        """
        Génère multiples scénarios futurs (pour visualisation avec Seaborn)
        """
        scenarios = []
        
        for i in range(n_scenarios):
            noise = np.random.normal(0, 1, (1, self.latent_dim))
            generated_sequence = self.generator.predict(noise, verbose=0)
            scenarios.append(generated_sequence.flatten())
        
        scenarios = np.array(scenarios)
        print(f"📈 GAN: {n_scenarios} scénarios futurs générés")
        
        return scenarios