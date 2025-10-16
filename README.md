# IGNN: Integrated Graph Neural Network for Air Quality Prediction

## Overview

IGNN (Integrated Graph Neural Network) is a deep learning model for predicting PM2.5 and O3 concentrations in urban agglomerations.

**Paper**: "A deep learning approach predicts O3 increase and PM2.5 declines under high emission scenario across the Northern China urban agglomeration"

## Model Features

- Combines graph convolutional networks and temporal convolution to capture spatial relationships and temporal patterns between monitoring stations
- Uses channel attention mechanism to enhance important features
- Employs Chebyshev polynomials for efficient graph convolution
- Simultaneously predicts PM2.5 and O3 pollutant concentrations

## Performance

| Model | PM2.5 MAE | PM2.5 IA | O3 MAE | O3 IA |
|-------|-----------|----------|--------|-------|
| XGBoost | 48.79 | 0.69 | 27.59 | 0.89 |
| LightGBM | 48.75 | 0.67 | 29.13 | 0.86 |
| STGCN | 35.59 | 0.74 | 21.63 | 0.91 |
| **IGNN** | **29.64** | **0.79** | **19.54** | **0.93** |

## Usage

```python
import torch
from ignn_model import create_ignn_model

# Create model
model = create_ignn_model(
    graph=adjacency_matrix,    # Adjacency matrix
    in_dim=12,                # Input features
    enc_len=24,               # Input sequence length
    out_dim=2,                # Output features (PM2.5, O3)
    dec_len=8,                # Prediction length
    node_num=28,              # Number of stations
    device=device
)

# Forward pass
output = model((X, A_sym, A_wind))  # Output shape: (batch, dec_len, node_num, out_dim)
```

## Requirements

- Python 3.7+
- PyTorch 1.8+
- torch-geometric
- numpy, scipy, scikit-learn
