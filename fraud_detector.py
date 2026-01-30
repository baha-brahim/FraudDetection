"""
DBSCAN-based Fraud Detection System
Detects abnormal user behavior using density-based clustering
"""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from data_generator import UserBehaviorGenerator
from visualizer import FraudVisualizer


class FraudDetector:
    """DBSCAN-based fraud detection for user behavior analysis"""
    
    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        """
        Initialize the fraud detector
        
        Args:
            eps: Maximum distance between two samples to be neighbors
            min_samples: Minimum samples in a neighborhood to form a core point
        """
        self.eps = eps
        self.min_samples = min_samples
        self.scaler = StandardScaler()
        self.dbscan = None
        self.labels_ = None
        
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit DBSCAN model and predict clusters
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Cluster labels (-1 for noise/outliers)
        """
        # Standardize features (important for DBSCAN)
        X_scaled = self.scaler.fit_transform(X)
        
        # Apply DBSCAN
        self.dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        self.labels_ = self.dbscan.fit_predict(X_scaled)
        
        return self.labels_
    
    def get_cluster_summary(self, labels: np.ndarray) -> dict:
        """
        Generate summary statistics about clusters
        
        Args:
            labels: Cluster labels from DBSCAN
            
        Returns:
            Dictionary with cluster statistics
        """
        unique_labels = set(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(labels).count(-1)
        
        return {
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'noise_percentage': (n_noise / len(labels)) * 100,
            'cluster_labels': unique_labels
        }
    
    def analyze_results(self, df: pd.DataFrame, cluster_labels: np.ndarray):
        """
        Analyze and display DBSCAN results
        
        Args:
            df: Original DataFrame with labels
            cluster_labels: Cluster assignments from DBSCAN
        """
        # Add cluster labels to dataframe
        df_result = df.copy()
        df_result['cluster'] = cluster_labels
        df_result['predicted_label'] = df_result['cluster'].apply(
            lambda x: 'suspicious' if x == -1 else 'normal'
        )
        
        # Get summary statistics
        summary = self.get_cluster_summary(cluster_labels)
        
        # Display results
        print("\n" + "=" * 70)
        print("DBSCAN FRAUD DETECTION RESULTS")
        print("=" * 70)
        print(f"\nDBSCAN Parameters:")
        print(f"  - eps: {self.eps}")
        print(f"  - min_samples: {self.min_samples}")
        
        print(f"\nClustering Summary:")
        print(f"  - Number of clusters (normal behavior): {summary['n_clusters']}")
        print(f"  - Number of outliers (suspicious): {summary['n_noise']}")
        print(f"  - Percentage flagged as suspicious: {summary['noise_percentage']:.2f}%")
        
        # Analyze how well DBSCAN detected fraud
        print("\n" + "-" * 70)
        print("DETECTION PERFORMANCE")
        print("-" * 70)
        
        # Confusion matrix style analysis
        true_fraud = df_result[df_result['label'] == 'fraudulent']
        detected_fraud = df_result[df_result['predicted_label'] == 'suspicious']
        
        true_positives = len(true_fraud[true_fraud['predicted_label'] == 'suspicious'])
        false_negatives = len(true_fraud[true_fraud['predicted_label'] == 'normal'])
        false_positives = len(df_result[(df_result['label'] == 'normal') & 
                                       (df_result['predicted_label'] == 'suspicious')])
        true_negatives = len(df_result[(df_result['label'] == 'normal') & 
                                      (df_result['predicted_label'] == 'normal')])
        
        print(f"\nTrue Fraudulent Users: {len(true_fraud)}")
        print(f"Detected as Suspicious: {len(detected_fraud)}")
        print(f"\nTrue Positives (Fraud caught): {true_positives}")
        print(f"False Negatives (Fraud missed): {false_negatives}")
        print(f"False Positives (Normal flagged as fraud): {false_positives}")
        print(f"True Negatives (Normal correctly identified): {true_negatives}")
        
        if len(detected_fraud) > 0:
            precision = true_positives / len(detected_fraud)
            print(f"\nPrecision: {precision:.2%}")
        
        if len(true_fraud) > 0:
            recall = true_positives / len(true_fraud)
            print(f"Recall: {recall:.2%}")
        
        # Show examples of detected outliers
        print("\n" + "-" * 70)
        print("SAMPLE SUSPICIOUS USERS (Outliers Detected by DBSCAN)")
        print("-" * 70)
        suspicious_users = df_result[df_result['cluster'] == -1].head(10)
        print(suspicious_users[['user_id', 'actions_per_minute', 'failed_logins', 
                               'clicks_per_minute', 'session_duration_minutes', 
                               'label', 'cluster']])
        
        # Show cluster distribution
        print("\n" + "-" * 70)
        print("CLUSTER DISTRIBUTION")
        print("-" * 70)
        cluster_dist = df_result['cluster'].value_counts().sort_index()
        for cluster, count in cluster_dist.items():
            if cluster == -1:
                print(f"  Cluster {cluster} (OUTLIERS): {count} users")
            else:
                print(f"  Cluster {cluster}: {count} users")
        
        print("=" * 70 + "\n")
        
        return df_result


def main():
    """Main execution function"""
    print("\n" + "=" * 70)
    print("DBSCAN FRAUD DETECTION - User Behavior Analysis")
    print("=" * 70)
    
    # Step 1: Generate synthetic data
    print("\nStep 1: Generating synthetic user behavior data...")
    generator = UserBehaviorGenerator(random_state=42)
    df, X = generator.generate_dataset(n_normal=300, n_fraudulent=30)
    print(f"✓ Generated {len(df)} users ({len(df[df['label']=='normal'])} normal, "
          f"{len(df[df['label']=='fraudulent'])} fraudulent)")
    
    # Step 2: Apply DBSCAN
    print("\nStep 2: Applying DBSCAN clustering...")
    detector = FraudDetector(eps=0.5, min_samples=5)
    cluster_labels = detector.fit_predict(X)
    print("✓ DBSCAN clustering complete")
    
    # Step 3: Analyze results
    print("\nStep 3: Analyzing results...")
    df_result = detector.analyze_results(df, cluster_labels)
    
    # Step 4: Visualize
    print("Step 4: Generating visualizations...")
    visualizer = FraudVisualizer()
    visualizer.plot_clusters(df_result, X, cluster_labels)
    print("✓ Visualization complete")
    
    print("\n" + "=" * 70)
    print("KEY INSIGHTS - Why DBSCAN for Fraud Detection?")
    print("=" * 70)
    print("""
1. NO NEED TO SPECIFY NUMBER OF CLUSTERS (K)
   - DBSCAN automatically finds clusters based on density
   - Unlike K-means, you don't need to know how many types of fraud exist
   
2. AUTOMATIC OUTLIER DETECTION
   - Points marked as -1 are NOISE/OUTLIERS
   - These outliers represent suspicious behavior that doesn't fit normal patterns
   
3. HANDLES IRREGULAR CLUSTER SHAPES
   - DBSCAN can find clusters of any shape
   - Real-world user behavior doesn't always form spherical clusters
   
4. PARAMETER TUNING
   - eps: Controls how close points must be to form a cluster
   - min_samples: Minimum users needed to form a "normal" behavior group
   - Adjust these based on your tolerance for false positives/negatives
    """)
    print("=" * 70)


if __name__ == "__main__":
    main()
