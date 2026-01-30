"""
Visualization Module for DBSCAN Fraud Detection
Creates plots to visualize clusters and outliers
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns


class FraudVisualizer:
    """Visualize DBSCAN clustering results for fraud detection"""
    
    def __init__(self):
        """Initialize the visualizer with plotting style"""
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (15, 10)
    
    def plot_clusters(self, df: pd.DataFrame, X: np.ndarray, labels: np.ndarray):
        """
        Create comprehensive visualization of DBSCAN results
        
        Args:
            df: DataFrame with user data and labels
            X: Feature matrix
            labels: Cluster labels from DBSCAN
        """
        # Create a figure with multiple subplots
        fig = plt.figure(figsize=(16, 12))
        
        # Plot 1: PCA-reduced visualization of all features
        ax1 = plt.subplot(2, 3, 1)
        self._plot_pca_clusters(X, labels, df['label'].values, ax1)
        
        # Plot 2: Actions per minute vs Failed logins
        ax2 = plt.subplot(2, 3, 2)
        self._plot_2d_features(df, 'actions_per_minute', 'failed_logins', labels, ax2)
        
        # Plot 3: Clicks per minute vs Session duration
        ax3 = plt.subplot(2, 3, 3)
        self._plot_2d_features(df, 'clicks_per_minute', 'session_duration_minutes', labels, ax3)
        
        # Plot 4: Cluster size distribution
        ax4 = plt.subplot(2, 3, 4)
        self._plot_cluster_distribution(labels, ax4)
        
        # Plot 5: Feature comparison by cluster
        ax5 = plt.subplot(2, 3, 5)
        self._plot_feature_comparison(df, labels, ax5)
        
        # Plot 6: Detection performance
        ax6 = plt.subplot(2, 3, 6)
        self._plot_detection_performance(df, labels, ax6)
        
        plt.tight_layout()
        plt.savefig('c:\\Users\\baha\\Documents\\dbscan\\fraud_detection_results.png', 
                    dpi=300, bbox_inches='tight')
        print("✓ Saved visualization to fraud_detection_results.png")
        plt.show()
    
    def _plot_pca_clusters(self, X: np.ndarray, labels: np.ndarray, 
                          true_labels: np.ndarray, ax):
        """Plot clusters in 2D using PCA dimensionality reduction"""
        # Apply PCA to reduce to 2D
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)
        
        # Plot each cluster
        unique_labels = set(labels)
        colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
        
        for k, col in zip(unique_labels, colors):
            if k == -1:
                # Outliers in black
                col = [0, 0, 0, 1]
                marker = 'x'
                size = 100
                label = 'Outliers (Suspicious)'
            else:
                marker = 'o'
                size = 50
                label = f'Cluster {k}'
            
            class_member_mask = (labels == k)
            xy = X_pca[class_member_mask]
            ax.scatter(xy[:, 0], xy[:, 1], c=[col], marker=marker, 
                      s=size, alpha=0.7, label=label, edgecolors='black', linewidth=0.5)
        
        ax.set_title('DBSCAN Clustering (PCA-reduced 2D view)', fontsize=12, fontweight='bold')
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    def _plot_2d_features(self, df: pd.DataFrame, feature1: str, 
                         feature2: str, labels: np.ndarray, ax):
        """Plot two features with cluster coloring"""
        df_plot = df.copy()
        df_plot['cluster'] = labels
        
        # Separate outliers from clusters
        outliers = df_plot[df_plot['cluster'] == -1]
        clusters = df_plot[df_plot['cluster'] != -1]
        
        # Plot clusters
        if len(clusters) > 0:
            scatter = ax.scatter(clusters[feature1], clusters[feature2], 
                               c=clusters['cluster'], cmap='Spectral', 
                               s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
            plt.colorbar(scatter, ax=ax, label='Cluster ID')
        
        # Plot outliers
        if len(outliers) > 0:
            ax.scatter(outliers[feature1], outliers[feature2], 
                      c='black', marker='x', s=100, alpha=0.9, 
                      label='Outliers', linewidth=2)
        
        ax.set_xlabel(feature1.replace('_', ' ').title(), fontsize=10)
        ax.set_ylabel(feature2.replace('_', ' ').title(), fontsize=10)
        ax.set_title(f'{feature1.replace("_", " ").title()} vs '
                    f'{feature2.replace("_", " ").title()}', 
                    fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    def _plot_cluster_distribution(self, labels: np.ndarray, ax):
        """Plot distribution of users across clusters"""
        unique, counts = np.unique(labels, return_counts=True)
        
        colors = ['red' if x == -1 else 'steelblue' for x in unique]
        bars = ax.bar(range(len(unique)), counts, color=colors, alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(count)}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Cluster ID (-1 = Outliers)', fontsize=10)
        ax.set_ylabel('Number of Users', fontsize=10)
        ax.set_title('User Distribution Across Clusters', fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(unique)))
        ax.set_xticklabels([f'{x}' for x in unique])
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_feature_comparison(self, df: pd.DataFrame, labels: np.ndarray, ax):
        """Compare average feature values for clusters vs outliers"""
        df_plot = df.copy()
        df_plot['cluster_type'] = ['Outlier' if x == -1 else 'Normal' for x in labels]
        
        feature_cols = ['actions_per_minute', 'failed_logins', 
                       'clicks_per_minute', 'session_duration_minutes']
        
        # Calculate means for each group
        means_normal = df_plot[df_plot['cluster_type'] == 'Normal'][feature_cols].mean()
        means_outlier = df_plot[df_plot['cluster_type'] == 'Outlier'][feature_cols].mean()
        
        x = np.arange(len(feature_cols))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, means_normal, width, label='Normal Clusters', 
                      color='steelblue', alpha=0.7, edgecolor='black')
        bars2 = ax.bar(x + width/2, means_outlier, width, label='Outliers (Suspicious)', 
                      color='red', alpha=0.7, edgecolor='black')
        
        ax.set_xlabel('Features', fontsize=10)
        ax.set_ylabel('Average Value', fontsize=10)
        ax.set_title('Feature Comparison: Normal vs Suspicious', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f.replace('_', '\n') for f in feature_cols], fontsize=8)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_detection_performance(self, df: pd.DataFrame, labels: np.ndarray, ax):
        """Plot confusion matrix style performance visualization"""
        df_plot = df.copy()
        df_plot['predicted'] = ['Suspicious' if x == -1 else 'Normal' for x in labels]
        df_plot['actual'] = df_plot['label'].apply(
            lambda x: 'Fraudulent' if x == 'fraudulent' else 'Normal'
        )
        
        # Create confusion matrix
        cm = pd.crosstab(df_plot['actual'], df_plot['predicted'])
        
        # Plot heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                   cbar_kws={'label': 'Count'}, linewidths=2, linecolor='black')
        
        ax.set_xlabel('Predicted Label', fontsize=10, fontweight='bold')
        ax.set_ylabel('Actual Label', fontsize=10, fontweight='bold')
        ax.set_title('Detection Performance Matrix', fontsize=12, fontweight='bold')
        
        # Add performance metrics as text
        if 'Fraudulent' in cm.index and 'Suspicious' in cm.columns:
            tp = cm.loc['Fraudulent', 'Suspicious'] if 'Suspicious' in cm.columns else 0
            fn = cm.loc['Fraudulent', 'Normal'] if 'Normal' in cm.columns else 0
            fp = cm.loc['Normal', 'Suspicious'] if 'Suspicious' in cm.columns else 0
            
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            
            textstr = f'Recall: {recall:.1%}\nPrecision: {precision:.1%}'
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=props)


if __name__ == "__main__":
    print("This module is meant to be imported by fraud_detector.py")
    print("Run: python fraud_detector.py")
