# Sign Language Digit Recognition

A comprehensive deep learning system for recognizing sign language digits (0-9) using Convolutional Neural Networks (CNNs). This project includes extensive hyperparameter analysis, multiple CNN architectures, and detailed performance evaluation.

## 📋 Project Overview

This project implements and analyzes various CNN architectures for sign language digit recognition with a focus on:

- **Hyperparameter Analysis**: Batch size, learning rate, epochs, dropout, regularization
- **Multiple CNN Architectures**: Basic CNN, Advanced CNN, ResNet-inspired, Attention-based
- **Comprehensive Evaluation**: Confusion matrix, accuracy, precision/recall, AUC-ROC
- **Advanced Visualizations**: Feature maps, learning curves, interactive dashboards

## 🚀 Quick Start

### Prerequisites

```bash
# Install required packages
pip install -r requirements.txt
```

### Running the Analysis

#### Option 1: Complete Analysis (Recommended)
```bash
python main_analysis.py
```

#### Option 2: Quick Analysis (Faster, fewer experiments)
```bash
python main_analysis.py --quick_mode
```

#### Option 3: Test with Sample Data
```bash
python main_analysis.py --use_sample_data --quick_mode
```

### Command Line Options

- `--data_dir`: Directory for dataset storage (default: 'data')
- `--results_dir`: Directory for results storage (default: 'results')
- `--use_sample_data`: Use synthetic sample data for testing
- `--quick_mode`: Run quick analysis with fewer experiments

## 📁 Project Structure

```
Sign_Language_Recognition/
│
├── main_analysis.py           # Main analysis script
├── data_loader.py            # Data loading and preprocessing
├── cnn_models.py             # CNN model architectures
├── evaluation_metrics.py     # Evaluation and metrics
├── hyperparameter_analysis.py # Hyperparameter tuning
├── visualization.py          # Advanced visualizations
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── data/                     # Dataset directory
├── results/                  # Analysis results
│   ├── models/              # Trained models
│   └── plots/               # Generated visualizations
└── Assignment#1.pdf         # Assignment description
```

## 🎯 Features

### 1. Data Loading and Preprocessing
- Automatic dataset download from Kaggle (with API credentials)
- Synthetic data generation for testing
- Data normalization and augmentation
- Train/validation/test split with stratification

### 2. CNN Architectures

#### Basic CNN
- 3 convolutional blocks with batch normalization
- Dropout regularization
- Dense layers with L2 regularization

#### Advanced CNN
- 4 convolutional blocks with double convolutions
- Global average pooling
- Enhanced regularization

#### ResNet-inspired CNN
- Residual connections
- Skip connections for better gradient flow
- Deeper architecture with residual blocks

#### Attention-based CNN
- Spatial attention mechanism
- Feature map weighting
- Enhanced feature selection

### 3. Hyperparameter Analysis

The system analyzes the following hyperparameters:

- **Batch Size**: [16, 32, 64, 128]
- **Learning Rate**: [0.0001, 0.001, 0.01]
- **Dropout Rate**: [0.3, 0.5, 0.7]
- **L2 Regularization**: [1e-5, 1e-4, 1e-3]
- **Optimizers**: [Adam, SGD, RMSprop]
- **Architectures**: [Basic, Advanced, ResNet, Attention]

### 4. Evaluation Metrics

- **Accuracy**: Overall and per-class
- **Precision & Recall**: Macro and weighted averages
- **F1-Score**: Balanced performance metric
- **Confusion Matrix**: Detailed classification analysis
- **ROC-AUC**: Area under the ROC curve
- **Training Metrics**: Loss curves, training time

### 5. Visualizations

- Dataset overview and class distribution
- Sample image variations per class
- Pixel intensity analysis
- Feature map visualizations
- Learning curves comparison
- Confusion matrix heatmaps
- Interactive performance dashboard
- Hyperparameter comparison plots

## 📊 Results and Analysis

The analysis generates comprehensive results including:

### Generated Files

1. **Visualizations** (`results/plots/`):
   - `dataset_overview.png`: Dataset statistics and samples
   - `model_comparison.png`: Performance comparison across models
   - `learning_curves_comparison.png`: Training progress comparison
   - `confusion_matrices_comparison.png`: Classification performance
   - `interactive_dashboard.html`: Interactive results exploration

2. **Data Files** (`results/`):
   - `detailed_results_YYYYMMDD_HHMMSS.csv`: Complete experiment results
   - `analysis_report_YYYYMMDD_HHMMSS.json`: Structured analysis report
   - `summary_statistics_YYYYMMDD_HHMMSS.txt`: Human-readable summary

3. **Models** (`results/models/`):
   - `*_best_model.h5`: Saved best models from each experiment

### Key Findings

The analysis provides insights into:

- **Best Architecture**: Which CNN design performs best
- **Optimal Hyperparameters**: Best combination for accuracy and efficiency
- **Training Efficiency**: Time vs. performance trade-offs
- **Regularization Effects**: Impact of dropout and L2 regularization
- **Batch Size Impact**: Memory vs. convergence considerations

## 🔧 Customization

### Adding New Architectures

Extend the `CNNModelBuilder` class in `cnn_models.py`:

```python
def build_custom_cnn(self, dropout_rate=0.5, l2_reg=1e-4):
    # Your custom architecture here
    model = Sequential([...])
    return model
```

### Custom Hyperparameters

Modify the `HyperparameterConfig` class:

```python
def __init__(self):
    self.batch_sizes = [16, 32, 64]  # Your custom ranges
    self.learning_rates = [0.001, 0.01]
    # ... other parameters
```

### Additional Metrics

Extend the `ModelEvaluator` class:

```python
def custom_metric(self, y_true, y_pred):
    # Your custom evaluation metric
    return metric_value
```

## 📈 Performance Optimization

### GPU Usage
The system automatically detects and configures GPUs:
```python
# Automatic GPU memory growth
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

### Memory Management
- Efficient batch processing
- Model checkpointing for large experiments
- Automatic cleanup of temporary files

### Speed Optimization
- Parallel hyperparameter experiments (when possible)
- Optimized data loading pipelines
- Early stopping to prevent overtraining

## 🐛 Troubleshooting

### Common Issues

1. **CUDA/GPU Issues**:
   ```bash
   # Check GPU availability
   python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
   ```

2. **Memory Errors**:
   - Reduce batch size in experiments
   - Use `--quick_mode` for faster analysis
   - Close other applications using GPU memory

3. **Dataset Download Issues**:
   - Set up Kaggle API credentials: `~/.kaggle/kaggle.json`
   - Or use `--use_sample_data` for synthetic data

4. **Import Errors**:
   ```bash
   # Ensure all dependencies are installed
   pip install -r requirements.txt
   ```

### Performance Tips

- Use `--quick_mode` for initial testing
- Monitor system resources during long experiments
- Use tensorboard for detailed training monitoring
- Save intermediate results frequently

## 📚 Technical Details

### Dataset Requirements
- Image size: 64x64 pixels
- Channels: 1 (grayscale)
- Classes: 10 (digits 0-9)
- Format: Either CSV files (X.csv, Y.csv) or image directories

### Model Architecture Details
- Input shape: (64, 64, 1)
- Output: 10 classes (softmax activation)
- Loss function: Categorical crossentropy
- Metrics: Accuracy, precision, recall, F1-score

### Experiment Configuration
- Cross-validation: Train/Validation/Test split
- Early stopping: Prevents overfitting
- Learning rate scheduling: Adaptive learning
- Model checkpointing: Saves best models

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is created for academic purposes. Please cite appropriately if used in research.

## 🙏 Acknowledgments

- Sign Language Digits Dataset: [Kaggle Dataset](https://www.kaggle.com/ardamavi/sign-language-digits-dataset)
- TensorFlow/Keras for deep learning framework
- Scikit-learn for evaluation metrics
- Matplotlib/Seaborn for visualizations

---
