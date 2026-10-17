# Deep Learning Lab — Five Experiments

A structured, beginner-friendly implementation of five machine-learning experiments. Each program prints evaluation results and saves visualizations in the `outputs/` folder.

## Experiments

1. **Single-Layer Perceptron** — AND gate; output table and decision-boundary plot.
2. **Artificial Neural Network (ANN)** — Iris dataset; accuracy, classification report, confusion matrix.
3. **Deep Neural Network (DNN)** — MNIST; training curves and a predicted digit.
4. **CNN for Handwritten Digit Recognition** — MNIST; training curves and predicted digit.
5. **CNN for Image Classification** — CIFAR-10; training curves and a grid of predicted color images.

## 1. Set up the environment

Recommended: Python 3.11 in a virtual environment.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py -3.11` is not available, install Python 3.11 first and enable **Add Python to PATH** during installation.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Run an experiment

From the project root, run one command at a time:

```bash
python experiments/01_perceptron.py
python experiments/02_ann_iris.py
python experiments/03_dnn_mnist.py
python experiments/04_cnn_mnist.py
python experiments/05_cnn_cifar10.py
```

The first MNIST/CIFAR-10 run downloads the datasets, so an internet connection is required. Training time depends on your CPU/GPU. The scripts use small, practical epoch counts to make lab demonstrations manageable.

## 3. Visual outputs

The scripts create the `outputs/` directory automatically. Expected image files include:

- `01_perceptron_decision_boundary.png`
- `02_ann_iris_confusion_matrix.png`
- `03_dnn_mnist_training.png`, `03_dnn_mnist_prediction.png`
- `04_cnn_mnist_training.png`, `04_cnn_mnist_prediction.png`
- `05_cnn_cifar10_training.png`, `05_cnn_cifar10_predictions.png`

## Experiment record format

For each experiment, write: **Aim → Theory → Algorithm → Program → Output/Visualisation → Result**. Accuracy can vary between runs and hardware; record the value printed by your own execution rather than copying a fixed expected number.

## Notes

- The Iris experiment uses a stratified train/test split and fits the scaler only on the training data.
- MNIST and CIFAR-10 labels are integer class IDs, so sparse categorical cross-entropy is used.
- Plots are saved as PNG files as well as displayed.
