"""
Data Generator for User Behavior Simulation
Generates synthetic user behavior data with normal and anomalous patterns
"""

import numpy as np
import pandas as pd
from typing import Tuple


class UserBehaviorGenerator:
    """Generate synthetic user behavior data for fraud detection"""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the data generator
        
        Args:
            random_state: Random seed for reproducibility
        """
        np.random.seed(random_state)
    
    def generate_normal_users(self, n_users: int = 300) -> pd.DataFrame:
        """
        Generate normal user behavior patterns
        
        Args:
            n_users: Number of normal users to generate
            
        Returns:
            DataFrame with normal user behavior features
        """
        # Normal users have consistent, reasonable behavior
        data = {
            'user_id': [f'user_{i}' for i in range(n_users)],
            'actions_per_minute': np.random.normal(15, 5, n_users).clip(5, 30),
            'failed_logins': np.random.poisson(0.5, n_users).clip(0, 3),
            'clicks_per_minute': np.random.normal(8, 3, n_users).clip(2, 18),
            'session_duration_minutes': np.random.normal(25, 10, n_users).clip(10, 60)
        }
        
        df = pd.DataFrame(data)
        df['label'] = 'normal'
        return df
    
    def generate_fraudulent_users(self, n_users: int = 30) -> pd.DataFrame:
        """
        Generate fraudulent/suspicious user behavior patterns
        
        Args:
            n_users: Number of fraudulent users to generate
            
        Returns:
            DataFrame with fraudulent user behavior features
        """
        user_ids = [f'fraud_{i}' for i in range(n_users)]
        
        # Create different types of fraudulent behavior
        fraud_types = []
        
        # Type 1: Bot-like behavior (very high actions and clicks)
        n_bots = n_users // 3
        bots = {
            'user_id': user_ids[:n_bots],
            'actions_per_minute': np.random.uniform(50, 100, n_bots),
            'failed_logins': np.random.poisson(0.3, n_bots).clip(0, 2),
            'clicks_per_minute': np.random.uniform(40, 80, n_bots),
            'session_duration_minutes': np.random.uniform(5, 15, n_bots)
        }
        fraud_types.append(pd.DataFrame(bots))
        
        # Type 2: Brute force attackers (many failed logins)
        n_brute = n_users // 3
        brute_force = {
            'user_id': user_ids[n_bots:n_bots + n_brute],
            'actions_per_minute': np.random.uniform(3, 10, n_brute),
            'failed_logins': np.random.uniform(10, 25, n_brute),
            'clicks_per_minute': np.random.uniform(2, 8, n_brute),
            'session_duration_minutes': np.random.uniform(2, 8, n_brute)
        }
        fraud_types.append(pd.DataFrame(brute_force))
        
        # Type 3: Suspicious rapid activity (high actions, very short sessions)
        n_rapid = n_users - n_bots - n_brute
        rapid_activity = {
            'user_id': user_ids[n_bots + n_brute:],
            'actions_per_minute': np.random.uniform(35, 60, n_rapid),
            'failed_logins': np.random.uniform(5, 15, n_rapid),
            'clicks_per_minute': np.random.uniform(25, 45, n_rapid),
            'session_duration_minutes': np.random.uniform(1, 5, n_rapid)
        }
        fraud_types.append(pd.DataFrame(rapid_activity))
        
        # Combine all fraud types
        df = pd.concat(fraud_types, ignore_index=True)
        df['label'] = 'fraudulent'
        return df
    
    def generate_dataset(self, 
                        n_normal: int = 300, 
                        n_fraudulent: int = 30) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Generate complete dataset with both normal and fraudulent users
        
        Args:
            n_normal: Number of normal users
            n_fraudulent: Number of fraudulent users
            
        Returns:
            Tuple of (DataFrame with all features, numpy array of feature values only)
        """
        # Generate both types of users
        normal_df = self.generate_normal_users(n_normal)
        fraud_df = self.generate_fraudulent_users(n_fraudulent)
        
        # Combine datasets
        full_df = pd.concat([normal_df, fraud_df], ignore_index=True)
        
        # Shuffle the data
        full_df = full_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Extract feature matrix (excluding user_id and label)
        feature_cols = ['actions_per_minute', 'failed_logins', 
                       'clicks_per_minute', 'session_duration_minutes']
        X = full_df[feature_cols].values
        
        return full_df, X
    
    def print_dataset_summary(self, df: pd.DataFrame):
        """
        Print summary statistics of the generated dataset
        
        Args:
            df: DataFrame to summarize
        """
        print("=" * 60)
        print("DATASET SUMMARY")
        print("=" * 60)
        print(f"\nTotal users: {len(df)}")
        print(f"Normal users: {len(df[df['label'] == 'normal'])}")
        print(f"Fraudulent users: {len(df[df['label'] == 'fraudulent'])}")
        print("\n" + "-" * 60)
        print("Feature Statistics by User Type:")
        print("-" * 60)
        print("\nNormal Users:")
        print(df[df['label'] == 'normal'].describe())
        print("\nFraudulent Users:")
        print(df[df['label'] == 'fraudulent'].describe())
        print("=" * 60)


if __name__ == "__main__":
    # Test the data generator
    generator = UserBehaviorGenerator()
    df, X = generator.generate_dataset(n_normal=300, n_fraudulent=30)
    generator.print_dataset_summary(df)
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"First 5 rows of data:\n{df.head()}")
