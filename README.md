# Explainable AI for Sentinel-2 Classification

## Overview
This repository contains a research-grade, end-to-end Python framework for classifying satellite imagery from the EuroSAT dataset using multiple deep learning architectures (including CNNs, ResNet, EfficientNet, and ViT). 

The primary goal of this project is to rigorously compare four Explainable AI (XAI) methods:
- **Grad-CAM**
- **SHAP**
- **Integrated Gradients** (via Captum)
- **LIME**

By evaluating these XAI methods, the project assesses model interpretability, computational efficiency, and robustness, ultimately producing a professional-grade repository suitable for academic and professional portfolios.

## Repository Structure

```text
Project 3/
├── checkpoints/           # Model training checkpoints
├── data/                  # EuroSAT dataset and corresponding splits
├── figures/               # Saved figures and visualizations (e.g., XAI heatmaps)
├── models/                # Saved model weights
├── notebooks/             # Jupyter notebooks for interactive analysis and XAI visualization
├── outputs/               # Generated reports, metrics, and logs
├── src/                   # Source code for the framework
│   ├── dataset.py         # PyTorch dataset wrappers and dataloaders for EuroSAT
│   ├── preprocessing.py   # Data augmentation and transformation pipelines
│   └── visualization.py   # Utilities for plotting class distributions and sample images
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Setup Instructions

1. **Navigate to the project directory**:
   ```bash
   cd "Project 3"
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install the required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *The main dependencies include `torch`, `torchvision`, `timm`, `shap`, `captum`, `grad-cam`, and `lime`.*

## Source Code Details

The `src/` directory contains modular, reusable components for the machine learning pipeline:

- **`dataset.py`**: Handles downloading the EuroSAT dataset, splitting it into training (70%), validation (15%), and testing (15%) sets with a fixed random seed for reproducibility, and generating PyTorch DataLoaders.
- **`preprocessing.py`**: Defines robust data augmentation strategies (rotations, flips, color jitter) for training and standard normalization pipelines for validation and testing.
- **`visualization.py`**: Provides tools for data exploration, including plotting the EuroSAT class distribution (publication-quality bar charts) and generating grids of sample images from each land cover class.

## Getting Started

To get started with training and XAI evaluation, you can begin by exploring the data via `src/visualization.py` or jumping into the interactive Jupyter notebooks provided in the `notebooks/` directory to run the XAI algorithms on trained models.
