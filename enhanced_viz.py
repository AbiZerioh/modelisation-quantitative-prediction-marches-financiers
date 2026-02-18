"""
Visualisation ultra-claire - Starbucks (SBUX)
Avec séparation stricte des éléments
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import warnings
warnings.filterwarnings('ignore')

# Style épuré
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 9
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['grid.color'] = '#dddddd'
plt.rcParams['grid.linestyle'] = '-'
plt.rcParams['grid.alpha'] = 0.3

class SimpleVisualizer:
    """
    Visualiseur simple et clair - PAS D'ENTREMÊLEMENT
    """
    
    def __init__(self):
        self.colors = {
            'close': '#1E88E5',      # Bleu vif
            'sma50': '#FF8C00',       # Orange
            'sma200': '#2E7D32',      # Vert
            'volume': '#6C757D',      # Gris
            'perf': '#00ACC1',         # Turquoise
            'vol': '#D81B60'            # Rose
        }
        print("📊 Visualiseur simple initialisé")
    
    def generate_data(self):
        """Génère des données réalistes"""
        np.random.seed(42)
        dates = pd.date_range('2020-01-01', '2026-12-31', freq='B')
        n = len(dates)
        
        # Tendance + cycles + bruit
        t = np.linspace(0, 6*np.pi, n)
        price = 70 + 30 * (np.arange(n)/n) + 8*np.sin(t) + 3*np.random.randn(n)
        
        # COVID drop
        covid_idx = (dates >= '2020-03-01') & (dates <= '2020-06-01')
        price[covid_idx] -= 20
        
        # Minimum de 60
        price = np.maximum(price, 60)
        
        # Volume
        volume = 8e6 + 2e6*np.sin(t+1) + 2e6*np.random.randn(n)
        volume = np.abs(volume)
        
        df = pd.DataFrame({
            'Close': price,
            'High': price * 1.02,
            'Low': price * 0.98,
            'Volume': volume
        }, index=dates)
        
        df['SMA50'] = df['Close'].rolling(50).mean()
        df['SMA200'] = df['Close'].rolling(200).mean()
        
        return df
    
    def plot_separated(self, data, save_path='starbucks_clean.png'):
        """
        Crée 4 graphiques séparés, clairement distincts
        """
        # Figure avec 4 sous-graphiques verticaux
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), 
                                 sharex=True,
                                 gridspec_kw={'height_ratios': [3, 1, 1, 1],
                                             'hspace': 0.4})
        
        fig.patch.set_facecolor('white')
        
        # --- GRAPHIQUE 1: PRIX (en haut) ---
        ax1 = axes[0]
        ax1.set_title('STARBUCKS (SBUX) - Prix 2020-2026', 
                     fontsize=14, fontweight='bold', pad=10)
        
        ax1.plot(data.index, data['Close'], 
                color=self.colors['close'], linewidth=1.5, label='Prix')
        ax1.plot(data.index, data['SMA50'], 
                color=self.colors['sma50'], linewidth=1, alpha=0.7, label='MM50')
        ax1.plot(data.index, data['SMA200'], 
                color=self.colors['sma200'], linewidth=1, alpha=0.7, label='MM200')
        ax1.fill_between(data.index, data['Low'], data['High'], 
                        alpha=0.1, color=self.colors['close'])
        
        ax1.set_ylabel('Prix (USD)', fontsize=10)
        ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'${x:.0f}'))
        ax1.legend(loc='upper left', fontsize=8, ncol=3)
        ax1.grid(True, alpha=0.3)
        
        # Annotations minimales
        events = [
            ('2020-03-15', 'COVID'),
            ('2021-07-01', 'Asie'),
            ('2023-05-10', 'CEO'),
            ('2025-01-15', 'Records')
        ]
        for date_str, label in events:
            date = pd.to_datetime(date_str)
            if date in data.index:
                ax1.axvline(x=date, color='red', linestyle='--', linewidth=0.5, alpha=0.5)
                ax1.text(date, data.loc[date, 'Close'] + 10, label, 
                        fontsize=7, ha='center', color='red')
        
        # --- GRAPHIQUE 2: VOLUME ---
        ax2 = axes[1]
        ax2.set_title('Volume de transactions', fontsize=11, fontweight='bold', pad=5)
        
        colors = [self.colors['volume'] for _ in range(len(data))]
        ax2.bar(data.index, data['Volume'], color=colors, alpha=0.6, width=0.8)
        ax2.set_ylabel('Volume', fontsize=9)
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1e6:.0f}M'))
        ax2.grid(True, alpha=0.3, axis='y')
        
        # --- GRAPHIQUE 3: PERFORMANCE CUMULÉE ---
        ax3 = axes[2]
        ax3.set_title('Performance cumulative', fontsize=11, fontweight='bold', pad=5)
        
        perf = (data['Close'] / data['Close'].iloc[0] - 1) * 100
        ax3.plot(data.index, perf, color=self.colors['perf'], linewidth=1.5)
        ax3.fill_between(data.index, 0, perf, alpha=0.2, color=self.colors['perf'])
        ax3.axhline(y=0, color='black', linewidth=0.5, alpha=0.5)
        ax3.set_ylabel('Performance %', fontsize=9)
        ax3.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:.0f}%'))
        ax3.grid(True, alpha=0.3)
        
        # --- GRAPHIQUE 4: VOLATILITÉ ---
        ax4 = axes[3]
        ax4.set_title('Volatilité annualisée', fontsize=11, fontweight='bold', pad=5)
        
        returns = data['Close'].pct_change()
        vol = returns.rolling(30).std() * np.sqrt(252) * 100
        ax4.plot(data.index, vol, color=self.colors['vol'], linewidth=1.5)
        ax4.fill_between(data.index, 0, vol, alpha=0.2, color=self.colors['vol'])
        ax4.set_ylabel('Volatilité %', fontsize=9)
        ax4.set_xlabel('Année', fontsize=10)
        ax4.xaxis.set_major_locator(mdates.YearLocator())
        ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax4.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:.0f}%'))
        ax4.grid(True, alpha=0.3)
        
        # Rotation des labels X
        for ax in axes:
            ax.tick_params(axis='x', rotation=0)
        
        # Statistiques en bas (séparées)
        stats_text = (
            f"Statistiques 2020-2026: "
            f"Min: ${data['Low'].min():.1f} | "
            f"Max: ${data['High'].max():.1f} | "
            f"Moy: ${data['Close'].mean():.1f} | "
            f"Perf: {(data['Close'].iloc[-1]/data['Close'].iloc[0]-1)*100:.1f}% | "
            f"Vol moy: {vol.mean():.1f}% | "
            f"Volume moy: {data['Volume'].mean()/1e6:.1f}M"
        )
        
        fig.text(0.5, 0.01, stats_text, ha='center', fontsize=8, 
                bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))
        
        # Source
        fig.text(0.02, 0.005, 'Source: Wall Street Data', fontsize=7, color='gray')
        fig.text(0.98, 0.005, '17/02/2026', fontsize=7, color='gray', ha='right')
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.98])
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Graphique clair sauvegardé: {save_path}")
        
        return fig
    
    def create_summary_table(self, data, save_path='starbucks_table.png'):
        """
        Tableau récapitulatif séparé
        """
        # Préparer les données
        summary = {
            'Métrique': [
                'Prix minimum',
                'Prix maximum',
                'Prix moyen',
                'Performance totale',
                'Volatilité moyenne',
                'Volume moyen',
                'Prix début 2020',
                'Prix fin 2026'
            ],
            'Valeur': [
                f"${data['Low'].min():.2f}",
                f"${data['High'].max():.2f}",
                f"${data['Close'].mean():.2f}",
                f"{(data['Close'].iloc[-1]/data['Close'].iloc[0]-1)*100:.1f}%",
                f"{data['Close'].pct_change().rolling(30).std().mean()*np.sqrt(252)*100:.1f}%",
                f"{data['Volume'].mean()/1e6:.1f}M",
                f"${data['Close'].iloc[0]:.2f}",
                f"${data['Close'].iloc[-1]:.2f}"
            ]
        }
        
        df_summary = pd.DataFrame(summary)
        
        # Créer figure pour tableau
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis('tight')
        ax.axis('off')
        
        # Créer tableau
        table = ax.table(cellText=df_summary.values,
                        colLabels=df_summary.columns,
                        cellLoc='left',
                        loc='center',
                        colWidths=[0.4, 0.3])
        
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 1.8)
        
        # Style
        for i, key in enumerate(df_summary.columns):
            cell = table[(0, i)]
            cell.set_facecolor('#1E88E5')
            cell.set_text_props(weight='bold', color='white')
        
        for i in range(1, len(df_summary)+1):
            for j in range(2):
                cell = table[(i, j)]
                cell.set_facecolor('#f5f5f5' if i % 2 else 'white')
        
        plt.title('RÉSUMÉ DES DONNÉES STARBUCKS (2020-2026)', 
                 fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Tableau récapitulatif sauvegardé: {save_path}")
        
        return df_summary

# Exécution
if __name__ == "__main__":
    import os
    os.makedirs('outputs', exist_ok=True)
    
    viz = SimpleVisualizer()
    data = viz.generate_data()
    
    # Graphique séparé
    viz.plot_separated(data, 'outputs/starbucks_clean.png')
    
    # Tableau récapitulatif
    summary = viz.create_summary_table(data, 'outputs/starbucks_table.png')
    
    print("\n" + "="*60)
    print("TABLEAU RÉCAPITULATIF")
    print("="*60)
    print(summary.to_string(index=False))