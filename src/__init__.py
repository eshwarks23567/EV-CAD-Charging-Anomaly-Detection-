"""EV charging-station anomaly-detection package.

Modules:
    config     -- column names, physical limits, default paths
    data       -- robust CSV loading, validation and cleaning
    features   -- physics-based and station-relative feature engineering
    rules      -- interpretable rule-based detector
    model      -- AnomalyDetector (Isolation Forest + rule hybrid)
    evaluate   -- metrics, model comparison and plotting helpers
"""
