# BCSC 0482 – Neural Networks and Deep Learning Lab

This folder contains 14 separate beginner-friendly Jupyter notebooks, matching the experiment list.

## Experiments
1. Single Layer Perceptron
2. ANN using Iris / Breast Cancer
3. Deep Neural Network using MNIST
4. CNN for Handwritten Digit Recognition
5. CNN for CIFAR-10 Image Classification
6. Recurrent Neural Network
7. RNN for Time-Series Analysis
8. LSTM Model
9. LSTM for Stock Price Prediction
10. Transfer Learning using a Pre-trained CNN
11. Gated Recurrent Unit (GRU)
12. Generative Adversarial Network (GAN)
13. Pre-trained Model for NLP
14. Pre-trained Model for Image Processing

## How to run
**Recommended:** Google Colab (no local setup required for most experiments).
1. Open https://colab.research.google.com/
2. Upload a notebook from this folder.
3. Run cells from top to bottom.
4. For experiments 9 and 13, internet access is needed to download data/models.
5. For experiment 14, upload an image named `sample.jpg` or change `image_path`.

## Local setup
Use Python 3.10 or 3.11. Create a virtual environment if desired, then install:
```bash
pip install -r requirements.txt
```
For Jupyter:
```bash
jupyter notebook
```

## Requirements
- TensorFlow / Keras: neural-network experiments
- scikit-learn: datasets, preprocessing and splitting
- NumPy and Matplotlib: arrays and plots
- yfinance: stock-price data in experiment 9
- Transformers and PyTorch: pre-trained NLP model in experiment 13

## Notes
- The code prioritizes clarity over maximum accuracy or speed.
- Training times depend on hardware. Colab GPU can help with CNN, RNN, LSTM and GAN experiments.
- Stock-price prediction is only an educational example and must not be used for investment decisions.
- Pre-trained model weights and datasets may download automatically the first time.
