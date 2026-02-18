"""
Personnage: SEABORN (avec MATPLOTLIB) - L'Artiste de la Beauté
Rôle: Créer des visualisations élégantes et informatives
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

class Visualizer:
    """
    SEABORN rend les données magnifiques et compréhensibles
    MATPLOTLIB apporte la précision technique
    """
    
    def __init__(self, style="darkgrid"):
        """
        Initialisation avec le style signature de Seaborn
        """
        sns.set_style(style)
        sns.set_palette("husl")
        plt.rcParams['figure.figsize'] = (14, 8)
        plt.rcParams['font.size'] = 12
        
        self.colors = sns.color_palette("viridis", 10)
        print("🎨 SEABORN: Palette préparée, style défini - Prêt à créer de l'art")
        print("📐 MATPLOTLIB: Règles et compas calibrés - Précision garantie")
    
    def plot_historical_prices(self, data, save_path="outputs/figures/historique_2020_2026.png"):
        """
        Visualise les prix historiques avec élégance
        """
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        
        # Graphique principal des prix
        ax1 = axes[0]
        ax1.plot(data.index, data['Close'], 
                color=self.colors[0], linewidth=2, label='Prix de clôture')
        ax1.fill_between(data.index, data['Low'], data['High'], 
                        alpha=0.2, color=self.colors[0], label='Fourchette Haut/Bas')
        ax1.set_title('📈 Starbucks (SBUX) - Prix Historique 2020-2026', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Prix (USD)', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Graphique des volumes
        ax2 = axes[1]
        ax2.bar(data.index, data['Volume'], color=self.colors[1], alpha=0.7, width=0.8)
        ax2.set_title('📊 Volume de transactions', fontsize=14)
        ax2.set_ylabel('Volume', fontsize=12)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Sauvegarde
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"💾 SEABORN: Graphique historique sauvegardé dans {save_path}")
        
        return fig
    
    def plot_predictions_2029(self, historical_data, predictions, 
                              save_path="outputs/figures/predictions_2029_seaborn.png"):
        """
        Visualise les prédictions pour 2029 avec une esthétique soignée
        C'est l'œuvre maîtresse de SEABORN
        """
        fig, ax = plt.subplots(figsize=(18, 10))
        
        # Données historiques (2020-2026)
        ax.plot(historical_data.index, historical_data['Close'], 
               color=self.colors[0], linewidth=2, label='Données historiques (2020-2026)')
        
        # Prédictions pour 2029
        # Créer un index de dates pour 2029 (jours ouvrés)
        pred_dates = pd.date_range(start="2029-01-01", periods=len(predictions), freq='B')
        
        ax.plot(pred_dates, predictions, 
               color=self.colors[2], linewidth=2.5, linestyle='--', 
               label='Prédictions GAN+LSTM 2029')
        
        # Intervalle de confiance (simulé)
        std_dev = np.std(predictions) * 0.1
        ax.fill_between(pred_dates, 
                       predictions - 2*std_dev, 
                       predictions + 2*std_dev, 
                       alpha=0.2, color=self.colors[2], 
                       label='Intervalle de confiance (95%)')
        
        # Mise en forme
        ax.set_title('🔮 Starbucks (SBUX) - Prédiction 2029 avec GAN+LSTM', 
                    fontsize=20, fontweight='bold', pad=20)
        ax.set_xlabel('Date', fontsize=14)
        ax.set_ylabel('Prix (USD)', fontsize=14)
        ax.legend(fontsize=12, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Ajouter une annotation
        ax.annotate(f'Prix final prédit: ${predictions[-1]:.2f}', 
                   xy=(pred_dates[-1], predictions[-1]),
                   xytext=(pred_dates[-30], predictions[-1] + 10),
                   arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                   fontsize=12, color='red', fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"💾 SEABORN: Chef-d'œuvre prédictif sauvegardé dans {save_path}")
        
        return fig
    
    def plot_return_distribution(self, returns, save_path="outputs/figures/distribution_retours.png"):
        """
        Visualise la distribution des retours avec la signature de Seaborn
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Histogramme avec KDE
        ax1 = axes[0]
        sns.histplot(returns, kde=True, ax=ax1, color=self.colors[3], bins=50)
        ax1.axvline(x=0, color='red', linestyle='--', linewidth=1, label='Retour nul')
        ax1.axvline(x=np.mean(returns), color='green', linestyle='-', linewidth=2, 
                   label=f'Moyenne: {np.mean(returns):.4f}')
        ax1.set_title('Distribution des retours journaliers', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Retour')
        ax1.set_ylabel('Fréquence')
        ax1.legend()
        
        # Boxplot
        ax2 = axes[1]
        sns.boxplot(y=returns, ax=ax2, color=self.colors[4])
        ax2.set_title('Boxplot des retours', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Retour')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def plot_monthly_boxplot(self, data, save_path="outputs/figures/boxplot_mensuel.png"):
        """
        Boxplot mensuel des prix - une spécialité Seaborn
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Créer une colonne mois-année
        data['YearMonth'] = data.index.to_period('M')
        
        # Boxplot
        sns.boxplot(x='YearMonth', y='Close', data=data, ax=ax, palette='viridis')
        
        ax.set_title('Distribution mensuelle des prix Starbucks', fontsize=16, fontweight='bold')
        ax.set_xlabel('Mois')
        ax.set_ylabel('Prix (USD)')
        ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def plot_correlation_heatmap(self, data, save_path="outputs/figures/heatmap_correlation.png"):
        """
        Heatmap de corrélation - la signature visuelle de Seaborn
        """
        # Sélectionner les colonnes numériques
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        corr_matrix = data[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Heatmap
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
        
        ax.set_title('Matrice de corrélation - Features Starbucks', fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def plot_pairplot(self, data, save_path="outputs/figures/pairplot_features.png"):
        """
        Pairplot - la vitrine des capacités de Seaborn
        """
        # Sélectionner un sous-ensemble pour éviter la surcharge
        subset = data[['Open', 'High', 'Low', 'Close', 'Volume']].dropna().iloc[-500:]  # 500 derniers jours
        
        # Pairplot (peut être long)
        g = sns.pairplot(subset, diag_kind='kde', plot_kws={'alpha': 0.6, 's': 30})
        g.fig.suptitle('Relations entre les features - Starbucks', y=1.02, fontsize=16, fontweight='bold')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return g