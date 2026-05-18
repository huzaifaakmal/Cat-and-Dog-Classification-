# Deep Learning: Cat vs. Dog Image Classification

This repository contains a complete implementation of a Convolutional Neural Network (CNN) designed to distinguish between images of cats and dogs. The project is structured to guide you through data preprocessing, model building, training, and evaluation.

## 📁 Repository Structure

```text
.
├── training_set/                # Training data (8000 images)
│   ├── cats/                    # 4000 images of cats
│   └── dogs/                    # 4000 images of dogs
├── test_set/                    # Testing data (2000 images)
│   ├── cats/                    # 1000 images of cats
│   └── dogs/                    # 1000 images of dogs
├── Cat_And_Dog_Classification.ipynb # Step-by-step interactive notebook
├── train_and_test.py           # Automated training and testing script
├── cat_dog_model.keras          # Trained model (Native Keras format)
└── README.md                    # Project documentation
```

## 🚀 Getting Started

### 1. Requirements
Ensure you have Python 3.8+ installed. You can install the necessary dependencies using pip:

```bash
pip install tensorflow numpy matplotlib
```

### 2. Running the Project

#### Option A: Jupyter Notebook (Recommended for Learning)
1.  Start the Jupyter environment:
    ```bash
    python -m notebook
    ```
2.  Open **`Cat_And_Dog_Classification.ipynb`**.
3.  Follow the cells to preprocess data, train the model, and run predictions.

#### Option B: Python Script (Recommended for Automation)
To train the model and run a batch test automatically, execute:
```bash
python train_and_test.py
```

## 🧠 Model Pipeline

The model follows a classic CNN architecture optimized for image classification:

1.  **Convolution (2D)**: Applies 32 filters (3x3 kernel) to extract spatial features.
2.  **Activation (ReLU)**: Introduces non-linearity to the model.
3.  **Max Pooling**: Reduces dimensionality while retaining critical features (2x2 pool size).
4.  **Flattening**: Converts 2D feature maps into a 1D vector for the dense layers.
5.  **Full Connection (Dense)**: 
    *   **Hidden Layer**: 128 units with ReLU activation.
    *   **Output Layer**: 1 unit with Sigmoid activation for binary classification (Cat=0, Dog=1).

### Optimization
*   **Optimizer**: Adam
*   **Loss Function**: Binary Cross-Entropy
*   **Metric**: Accuracy

## 📊 Data Augmentation
To prevent overfitting and improve generalization, the training pipeline uses real-time data augmentation including:
*   Rescaling (Normalizing pixel values to [0, 1])
*   Shear Transformation
*   Zooming
*   Horizontal Flipping

## 📈 Performance
The model is trained for 5 epochs by default, achieving stable accuracy. For better performance on the cat dataset specifically, increasing the number of filters or training epochs is recommended.

---
*Created as part of the Machine Learning Semester 4 curriculum.*
