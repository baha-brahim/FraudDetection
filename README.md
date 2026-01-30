# DBSCAN Fraud Detection Project

## Overview
This project demonstrates the use of **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** for detecting abnormal user behavior and potential fraud-like activity. This is an academic project designed to understand how DBSCAN works in practice.

## What is DBSCAN?
DBSCAN is a clustering algorithm that:
- Groups together points that are closely packed (high-density regions)
- Marks points in low-density regions as **outliers/noise**
- **Does not require specifying the number of clusters (K)** beforehand
- Perfect for anomaly detection since outliers are naturally identified

## Project Objective
Detect suspicious user behavior by clustering normal users and flagging anomalies as potential fraud.

## Features Monitored
The system analyzes user behavior based on:
- **Actions per minute**: How many actions a user performs per minute
- **Failed login attempts**: Number of failed authentication attempts
- **Clicks in short time**: Rapid clicking behavior (potential bot activity)
- **Session duration**: How long a user stays active

## How It Works
1. **Data Generation**: Creates synthetic user behavior data with normal and anomalous patterns
2. **DBSCAN Clustering**: Applies DBSCAN to identify clusters of normal behavior
3. **Outlier Detection**: Points not belonging to any cluster are flagged as suspicious
4. **Visualization**: Displays clusters and outliers for analysis

## Project Structure
```
dbscan/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── data_generator.py         # Generates synthetic user behavior data
├── fraud_detector.py         # Main DBSCAN implementation
└── visualizer.py             # Visualization utilities
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python fraud_detector.py
```

This will:
1. Generate synthetic user behavior data
2. Apply DBSCAN clustering
3. Identify and flag suspicious users
4. Display visualization of results

## Parameters
- **eps**: Maximum distance between two samples to be considered neighbors (adjust based on your data)
- **min_samples**: Minimum number of samples in a neighborhood to form a core point

## Output
- **Clusters**: Groups of normal users with similar behavior patterns
- **Noise Points**: Outliers flagged as suspicious/potential fraud
- **Visualization**: 2D plot showing clusters and anomalies

## Educational Value
This project helps understand:
- How DBSCAN identifies clusters based on density
- Why DBSCAN is superior for anomaly detection (no need to specify K)
- Practical application of unsupervised learning in cybersecurity
- How to tune DBSCAN parameters (eps and min_samples)

## License
Academic/Educational Use Only
