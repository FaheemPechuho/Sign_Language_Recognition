"""
Advanced Visualization Tools for Sign Language Recognition Analysis
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import tensorflow as tf
from tensorflow.keras import Model
from pathlib import Path
import cv2
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class SignLanguageVisualizer:
    """
    Comprehensive visualization tools for sign language recognition analysis
    """
    
    def __init__(self, class_names=None, save_dir='visualizations'):
        """
        Initialize the visualizer
        
        Args:
            class_names: List of class names (default: digits 0-9)
            save_dir: Directory to save visualizations
        """
        self.class_names = class_names or [str(i) for i in range(10)]
        self.num_classes = len(self.class_names)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Set up matplotlib style
        plt.style.use('default')
        sns.set_palette("husl")
    
    def plot_dataset_overview(self, data_loader, save_path=None):
        """
        Create comprehensive dataset overview
        """
        fig = plt.figure(figsize=(20, 15))
        
        # Dataset statistics
        ax1 = plt.subplot(3, 4, (1, 2))
        dist_df = data_loader.get_class_distribution()
        x = np.arange(self.num_classes)
        width = 0.25
        
        ax1.bar(x - width, dist_df['Train'], width, label='Train', alpha=0.8, color='skyblue')
        ax1.bar(x, dist_df['Validation'], width, label='Validation', alpha=0.8, color='orange')
        ax1.bar(x + width, dist_df['Test'], width, label='Test', alpha=0.8, color='green')
        
        ax1.set_xlabel('Digit Class')
        ax1.set_ylabel('Number of Samples')
        ax1.set_title('Class Distribution Across Datasets')
        ax1.set_xticks(x)
        ax1.set_xticklabels(self.class_names)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # Sample images from each class
        for digit in range(min(10, self.num_classes)):
            ax = plt.subplot(3, 4, digit + 5)  # Start from position 5
            
            # Find samples for this digit
            digit_indices = np.where(np.argmax(data_loader.y_train, axis=1) == digit)[0]
            
            if len(digit_indices) > 0:
                idx = digit_indices[0]
                img = data_loader.X_train[idx].reshape(64, 64)
                
                ax.imshow(img, cmap='gray')
                ax.set_title(f'Digit {digit}')
                ax.axis('off')
        
        # Image statistics
        ax_stats = plt.subplot(3, 4, (3, 4))
        
        # Calculate pixel statistics
        pixel_stats = {
            'Mean': np.mean(data_loader.X_train),
            'Std': np.std(data_loader.X_train),
            'Min': np.min(data_loader.X_train),
            'Max': np.max(data_loader.X_train),
            'Total Samples': len(data_loader.X_train),
            'Image Shape': f"{data_loader.X_train.shape[1:3]}"
        }
        
        y_pos = np.arange(len(pixel_stats))
        values = [pixel_stats[key] if isinstance(pixel_stats[key], (int, float)) 
                 else 0 for key in pixel_stats.keys()]
        
        ax_stats.barh(y_pos[:4], values[:4], alpha=0.7)
        ax_stats.set_yticks(y_pos[:4])
        ax_stats.set_yticklabels(list(pixel_stats.keys())[:4])
        ax_stats.set_title('Dataset Statistics')
        ax_stats.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Dataset overview saved to {save_path}")
        
        plt.show()
    
    def plot_image_variations(self, data_loader, digit_class=0, num_samples=16, save_path=None):
        """
        Show variations within a single digit class
        """
        # Find samples for this digit
        digit_indices = np.where(np.argmax(data_loader.y_train, axis=1) == digit_class)[0]
        
        if len(digit_indices) < num_samples:
            num_samples = len(digit_indices)
            print(f"Only {num_samples} samples available for digit {digit_class}")
        
        cols = 4
        rows = (num_samples + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 3))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle(f'Variations in Digit {digit_class} Class', fontsize=16)
        
        for i in range(num_samples):
            row = i // cols
            col = i % cols
            
            idx = digit_indices[i]
            img = data_loader.X_train[idx].reshape(64, 64)
            
            axes[row, col].imshow(img, cmap='gray')
            axes[row, col].set_title(f'Sample {i+1}')
            axes[row, col].axis('off')
        
        # Hide empty subplots
        for i in range(num_samples, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Image variations plot saved to {save_path}")
        
        plt.show()
    
    def plot_pixel_intensity_analysis(self, data_loader, save_path=None):
        """
        Analyze pixel intensity distributions
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Overall pixel distribution
        all_pixels = data_loader.X_train.flatten()
        axes[0, 0].hist(all_pixels, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Overall Pixel Intensity Distribution')
        axes[0, 0].set_xlabel('Pixel Intensity')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(alpha=0.3)
        
        # Per-class mean images
        class_means = []
        for digit in range(self.num_classes):
            digit_indices = np.where(np.argmax(data_loader.y_train, axis=1) == digit)[0]
            if len(digit_indices) > 0:
                digit_samples = data_loader.X_train[digit_indices]
                mean_img = np.mean(digit_samples, axis=0)
                class_means.append(mean_img)
        
        if class_means:
            # Show first few mean images
            for i in range(min(4, len(class_means))):
                row = i // 2
                col = (i % 2) 
                if row == 0 and col == 1:
                    continue
                ax_idx = (1, 0) if row == 1 and col == 0 else (1, 1) if row == 1 else (0, 1)
                
                mean_img = class_means[i].reshape(64, 64)
                im = axes[ax_idx].imshow(mean_img, cmap='gray')
                axes[ax_idx].set_title(f'Mean Image - Digit {i}')
                axes[ax_idx].axis('off')
                plt.colorbar(im, ax=axes[ax_idx], shrink=0.6)
        
        # Pixel variance analysis
        axes[0, 1].hist(all_pixels, bins=30, alpha=0.5, label='All Classes', color='gray')
        
        colors = plt.cm.tab10(np.linspace(0, 1, min(5, self.num_classes)))
        for i, color in enumerate(colors):
            if i < self.num_classes:
                digit_indices = np.where(np.argmax(data_loader.y_train, axis=1) == i)[0]
                if len(digit_indices) > 0:
                    digit_pixels = data_loader.X_train[digit_indices].flatten()
                    axes[0, 1].hist(digit_pixels, bins=30, alpha=0.6, 
                                   label=f'Digit {i}', color=color)
        
        axes[0, 1].set_title('Pixel Distribution by Class')
        axes[0, 1].set_xlabel('Pixel Intensity')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Pixel intensity analysis saved to {save_path}")
        
        plt.show()
    
    def visualize_feature_maps(self, model, sample_image, layer_names=None, save_path=None):
        """
        Visualize feature maps from convolutional layers
        """
        if layer_names is None:
            # Get all conv layer names
            layer_names = [layer.name for layer in model.layers 
                          if 'conv' in layer.name.lower()][:8]  # Limit to first 8
        
        if not layer_names:
            print("No convolutional layers found in the model")
            return
        
        # Create a model that outputs feature maps
        outputs = [model.get_layer(name).output for name in layer_names]
        feature_model = Model(inputs=model.input, outputs=outputs)
        
        # Get feature maps
        sample_batch = np.expand_dims(sample_image, axis=0)
        feature_maps = feature_model.predict(sample_batch, verbose=0)
        
        # Plot feature maps
        n_layers = len(layer_names)
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()
        
        for i, (layer_name, feature_map) in enumerate(zip(layer_names, feature_maps)):
            if i >= 8:  # Limit to 8 layers
                break
                
            # Show first feature map of the layer
            if len(feature_map.shape) == 4:  # (batch, height, width, channels)
                feature_to_show = feature_map[0, :, :, 0]  # First channel
            else:
                continue
            
            axes[i].imshow(feature_to_show, cmap='viridis')
            axes[i].set_title(f'{layer_name}\nShape: {feature_map.shape[1:]}')
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(len(layer_names), 8):
            axes[i].axis('off')
        
        plt.suptitle('Convolutional Feature Maps', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature maps saved to {save_path}")
        
        plt.show()
    
    def plot_model_comparison(self, experiment_results, save_path=None):
        """
        Create comprehensive model comparison plots
        """
        if not experiment_results:
            print("No experiment results provided")
            return
        
        # Filter successful experiments
        successful_experiments = [exp for exp in experiment_results if 'error' not in exp]
        
        if not successful_experiments:
            print("No successful experiments found")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Extract data
        exp_names = [exp['experiment_name'] for exp in successful_experiments]
        accuracies = [exp['results']['accuracy'] for exp in successful_experiments]
        f1_scores = [exp['results']['f1_macro'] for exp in successful_experiments]
        precision_scores = [exp['results']['precision_macro'] for exp in successful_experiments]
        recall_scores = [exp['results']['recall_macro'] for exp in successful_experiments]
        training_times = [exp['training_time'] / 60 for exp in successful_experiments]  # Convert to minutes
        val_accuracies = [exp['best_val_accuracy'] for exp in successful_experiments]
        
        # 1. Accuracy comparison
        bars1 = axes[0, 0].bar(range(len(exp_names)), accuracies, 
                              color=plt.cm.viridis(np.linspace(0, 1, len(exp_names))), alpha=0.8)
        axes[0, 0].set_title('Test Accuracy Comparison')
        axes[0, 0].set_xlabel('Models')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xticks(range(len(exp_names)))
        axes[0, 0].set_xticklabels(exp_names, rotation=45, ha='right')
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, acc in zip(bars1, accuracies):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                           f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
        
        # 2. F1-Score comparison
        axes[0, 1].bar(range(len(exp_names)), f1_scores, 
                      color=plt.cm.plasma(np.linspace(0, 1, len(exp_names))), alpha=0.8)
        axes[0, 1].set_title('F1-Score Comparison')
        axes[0, 1].set_xlabel('Models')
        axes[0, 1].set_ylabel('F1-Score (Macro)')
        axes[0, 1].set_xticks(range(len(exp_names)))
        axes[0, 1].set_xticklabels(exp_names, rotation=45, ha='right')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # 3. Training time comparison
        axes[0, 2].bar(range(len(exp_names)), training_times, 
                      color=plt.cm.coolwarm(np.linspace(0, 1, len(exp_names))), alpha=0.8)
        axes[0, 2].set_title('Training Time Comparison')
        axes[0, 2].set_xlabel('Models')
        axes[0, 2].set_ylabel('Training Time (minutes)')
        axes[0, 2].set_xticks(range(len(exp_names)))
        axes[0, 2].set_xticklabels(exp_names, rotation=45, ha='right')
        axes[0, 2].grid(axis='y', alpha=0.3)
        
        # 4. Precision vs Recall
        scatter = axes[1, 0].scatter(precision_scores, recall_scores, 
                                   c=accuracies, cmap='viridis', s=100, alpha=0.7)
        axes[1, 0].set_title('Precision vs Recall')
        axes[1, 0].set_xlabel('Precision (Macro)')
        axes[1, 0].set_ylabel('Recall (Macro)')
        axes[1, 0].grid(alpha=0.3)
        plt.colorbar(scatter, ax=axes[1, 0], label='Accuracy')
        
        # Add labels for scatter plot
        for i, name in enumerate(exp_names):
            axes[1, 0].annotate(name.split('_')[0], (precision_scores[i], recall_scores[i]), 
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        # 5. Accuracy vs Training Time
        scatter2 = axes[1, 1].scatter(training_times, accuracies, 
                                    c=f1_scores, cmap='plasma', s=100, alpha=0.7)
        axes[1, 1].set_title('Accuracy vs Training Time')
        axes[1, 1].set_xlabel('Training Time (minutes)')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].grid(alpha=0.3)
        plt.colorbar(scatter2, ax=axes[1, 1], label='F1-Score')
        
        # 6. Validation vs Test Accuracy
        axes[1, 2].scatter(val_accuracies, accuracies, c='purple', alpha=0.7, s=100)
        axes[1, 2].plot([min(min(val_accuracies), min(accuracies)), 
                        max(max(val_accuracies), max(accuracies))], 
                       [min(min(val_accuracies), min(accuracies)), 
                        max(max(val_accuracies), max(accuracies))], 'r--', alpha=0.5)
        axes[1, 2].set_title('Test vs Validation Accuracy')
        axes[1, 2].set_xlabel('Best Validation Accuracy')
        axes[1, 2].set_ylabel('Test Accuracy')
        axes[1, 2].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Model comparison plot saved to {save_path}")
        
        plt.show()
    
    def plot_learning_curves_comparison(self, experiment_results, save_path=None):
        """
        Compare learning curves of different models
        """
        successful_experiments = [exp for exp in experiment_results if 'error' not in exp]
        
        if not successful_experiments:
            print("No successful experiments found")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(successful_experiments)))
        
        for exp, color in zip(successful_experiments, colors):
            history = exp['history']
            epochs = range(1, len(history['accuracy']) + 1)
            
            # Training accuracy
            axes[0, 0].plot(epochs, history['accuracy'], 
                           color=color, linewidth=2, alpha=0.8,
                           label=f"{exp['experiment_name']} (Train)")
            
            # Validation accuracy
            if history['val_accuracy']:
                axes[0, 1].plot(epochs, history['val_accuracy'], 
                               color=color, linewidth=2, alpha=0.8,
                               label=f"{exp['experiment_name']} (Val)")
            
            # Training loss
            axes[1, 0].plot(epochs, history['loss'], 
                           color=color, linewidth=2, alpha=0.8,
                           label=f"{exp['experiment_name']} (Train)")
            
            # Validation loss
            if history['val_loss']:
                axes[1, 1].plot(epochs, history['val_loss'], 
                               color=color, linewidth=2, alpha=0.8,
                               label=f"{exp['experiment_name']} (Val)")
        
        # Customize subplots
        axes[0, 0].set_title('Training Accuracy')
        axes[0, 0].set_xlabel('Epochs')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0, 0].grid(alpha=0.3)
        
        axes[0, 1].set_title('Validation Accuracy')
        axes[0, 1].set_xlabel('Epochs')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0, 1].grid(alpha=0.3)
        
        axes[1, 0].set_title('Training Loss')
        axes[1, 0].set_xlabel('Epochs')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1, 0].grid(alpha=0.3)
        
        axes[1, 1].set_title('Validation Loss')
        axes[1, 1].set_xlabel('Epochs')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Learning curves comparison saved to {save_path}")
        
        plt.show()
    
    def create_interactive_dashboard(self, experiment_results, save_path=None):
        """
        Create interactive dashboard using Plotly
        """
        successful_experiments = [exp for exp in experiment_results if 'error' not in exp]
        
        if not successful_experiments:
            print("No successful experiments found")
            return
        
        # Prepare data
        data = []
        for exp in successful_experiments:
            data.append({
                'Name': exp['experiment_name'],
                'Architecture': exp['config']['architecture'],
                'Batch Size': exp['config']['batch_size'],
                'Learning Rate': exp['config']['learning_rate'],
                'Dropout Rate': exp['config']['dropout_rate'],
                'Optimizer': exp['config']['optimizer'],
                'Test Accuracy': exp['results']['accuracy'],
                'F1 Score': exp['results']['f1_macro'],
                'Training Time (min)': exp['training_time'] / 60,
                'Best Val Accuracy': exp['best_val_accuracy']
            })
        
        df = pd.DataFrame(data)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Accuracy by Architecture', 'Training Time vs Accuracy',
                           'Hyperparameter Heatmap', 'Performance Metrics'),
            specs=[[{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "heatmap"}, {"type": "bar"}]]
        )
        
        # 1. Accuracy by architecture
        arch_acc = df.groupby('Architecture')['Test Accuracy'].mean().reset_index()
        fig.add_trace(
            go.Bar(x=arch_acc['Architecture'], y=arch_acc['Test Accuracy'],
                   name='Accuracy by Architecture', showlegend=False),
            row=1, col=1
        )
        
        # 2. Training time vs accuracy
        fig.add_trace(
            go.Scatter(x=df['Training Time (min)'], y=df['Test Accuracy'],
                      mode='markers', text=df['Name'],
                      marker=dict(size=df['F1 Score']*20, color=df['F1 Score'],
                                 colorscale='viridis', showscale=True),
                      name='Time vs Accuracy', showlegend=False),
            row=1, col=2
        )
        
        # 3. Hyperparameter correlation heatmap
        corr_data = df[['Batch Size', 'Learning Rate', 'Dropout Rate', 
                       'Test Accuracy', 'F1 Score']].corr()
        
        fig.add_trace(
            go.Heatmap(z=corr_data.values, x=corr_data.columns, y=corr_data.index,
                      colorscale='RdBu', zmid=0, showscale=False),
            row=2, col=1
        )
        
        # 4. Performance metrics comparison
        metrics = ['Test Accuracy', 'F1 Score', 'Best Val Accuracy']
        fig.add_trace(
            go.Bar(x=df['Name'], y=df['Test Accuracy'], name='Test Accuracy'),
            row=2, col=2
        )
        fig.add_trace(
            go.Bar(x=df['Name'], y=df['F1 Score'], name='F1 Score'),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text="Sign Language Recognition - Experiment Dashboard",
            showlegend=True,
            height=800
        )
        
        if save_path:
            fig.write_html(save_path)
            print(f"Interactive dashboard saved to {save_path}")
        
        fig.show()
    
    def plot_confusion_matrix_comparison(self, experiment_results, save_path=None):
        """
        Compare confusion matrices of different models
        """
        successful_experiments = [exp for exp in experiment_results if 'error' not in exp][:4]  # Limit to 4
        
        if not successful_experiments:
            print("No successful experiments found")
            return
        
        n_models = len(successful_experiments)
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, exp in enumerate(successful_experiments):
            cm = np.array(exp['results']['confusion_matrix'])
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                       xticklabels=self.class_names, yticklabels=self.class_names,
                       ax=axes[i])
            
            axes[i].set_title(f"{exp['experiment_name']}\nAccuracy: {exp['results']['accuracy']:.3f}")
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        # Hide unused subplots
        for i in range(n_models, 4):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix comparison saved to {save_path}")
        
        plt.show()

# Example usage and testing
if __name__ == "__main__":
    print("Advanced visualization tools initialized!")
    print("Use with data_loader and experiment_results for comprehensive analysis.")
