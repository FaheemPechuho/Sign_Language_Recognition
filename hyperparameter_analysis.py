"""
Hyperparameter Analysis and Tuning System for Sign Language Recognition
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import time
from datetime import datetime
import itertools
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

from cnn_models import CNNModelBuilder, HyperparameterConfig
from evaluation_metrics import ModelEvaluator

class HyperparameterAnalyzer:
    """
    Comprehensive hyperparameter analysis system
    """
    
    def __init__(self, data_loader, results_dir='results'):
        """
        Initialize the analyzer
        
        Args:
            data_loader: Instance of SignLanguageDataLoader
            results_dir: Directory to save results
        """
        self.data_loader = data_loader
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        self.model_builder = CNNModelBuilder()
        self.evaluator = ModelEvaluator()
        self.hp_config = HyperparameterConfig()
        
        self.experiment_results = []
        self.best_models = {}
        
    def run_single_experiment(self, config, experiment_name=None):
        """
        Run a single hyperparameter experiment
        
        Args:
            config: Dictionary containing hyperparameter configuration
            experiment_name: Name for this experiment
            
        Returns:
            Dictionary containing experiment results
        """
        if experiment_name is None:
            experiment_name = f"exp_{len(self.experiment_results) + 1}"
        
        print(f"\nRunning experiment: {experiment_name}")
        print(f"Configuration: {config}")
        
        start_time = time.time()
        
        try:
            # Build and compile model
            model = self.model_builder.get_model(
                architecture=config['architecture'],
                dropout_rate=config['dropout_rate'],
                l2_reg=config['l2_reg']
            )
            
            model = self.model_builder.compile_model(
                model,
                optimizer=config['optimizer'],
                learning_rate=config['learning_rate']
            )
            
            # Setup callbacks
            callbacks = self.model_builder.get_callbacks(
                patience=config['patience'],
                checkpoint_path=str(self.results_dir / f"{experiment_name}_best_model.h5")
            )
            
            # Train model
            print("Training model...")
            history = model.fit(
                self.data_loader.X_train,
                self.data_loader.y_train,
                batch_size=config['batch_size'],
                epochs=config['epochs'],
                validation_data=(self.data_loader.X_val, self.data_loader.y_val),
                callbacks=callbacks,
                verbose=0  # Reduce output for batch experiments
            )
            
            # Evaluate model
            results = self.evaluator.evaluate_model(
                model, self.data_loader.X_test, self.data_loader.y_test,
                batch_size=config['batch_size']
            )
            
            # Calculate training time
            training_time = time.time() - start_time
            
            # Store experiment results
            experiment_result = {
                'experiment_name': experiment_name,
                'config': config,
                'results': results,
                'training_time': training_time,
                'total_epochs': len(history.history['loss']),
                'best_val_accuracy': max(history.history.get('val_accuracy', [0])),
                'final_train_accuracy': history.history['accuracy'][-1],
                'final_val_accuracy': history.history.get('val_accuracy', [0])[-1],
                'history': {
                    'accuracy': history.history['accuracy'],
                    'val_accuracy': history.history.get('val_accuracy', []),
                    'loss': history.history['loss'],
                    'val_loss': history.history.get('val_loss', []),
                    'lr': history.history.get('lr', [])
                }
            }
            
            print(f"Experiment completed in {training_time:.2f}s")
            print(f"Final accuracy: {results['accuracy']:.4f}")
            
            return experiment_result
            
        except Exception as e:
            print(f"Error in experiment {experiment_name}: {str(e)}")
            return {
                'experiment_name': experiment_name,
                'config': config,
                'error': str(e),
                'training_time': time.time() - start_time
            }
    
    def run_batch_size_analysis(self):
        """
        Analyze the effect of different batch sizes
        """
        print("\n" + "="*50)
        print("BATCH SIZE ANALYSIS")
        print("="*50)
        
        base_config = {
            'learning_rate': 0.001,
            'dropout_rate': 0.5,
            'l2_reg': 1e-4,
            'architecture': 'basic',
            'optimizer': 'adam',
            'epochs': 30,
            'patience': 10
        }
        
        batch_sizes = [16, 32, 64, 128]
        batch_results = []
        
        for batch_size in batch_sizes:
            config = base_config.copy()
            config['batch_size'] = batch_size
            
            result = self.run_single_experiment(config, f"batch_size_{batch_size}")
            if 'error' not in result:
                batch_results.append(result)
                self.experiment_results.append(result)
        
        return batch_results
    
    def run_learning_rate_analysis(self):
        """
        Analyze the effect of different learning rates
        """
        print("\n" + "="*50)
        print("LEARNING RATE ANALYSIS")
        print("="*50)
        
        base_config = {
            'batch_size': 32,
            'dropout_rate': 0.5,
            'l2_reg': 1e-4,
            'architecture': 'basic',
            'optimizer': 'adam',
            'epochs': 30,
            'patience': 10
        }
        
        learning_rates = [0.0001, 0.001, 0.01]
        lr_results = []
        
        for lr in learning_rates:
            config = base_config.copy()
            config['learning_rate'] = lr
            
            result = self.run_single_experiment(config, f"lr_{lr}")
            if 'error' not in result:
                lr_results.append(result)
                self.experiment_results.append(result)
        
        return lr_results
    
    def run_dropout_analysis(self):
        """
        Analyze the effect of different dropout rates
        """
        print("\n" + "="*50)
        print("DROPOUT ANALYSIS")
        print("="*50)
        
        base_config = {
            'batch_size': 32,
            'learning_rate': 0.001,
            'l2_reg': 1e-4,
            'architecture': 'basic',
            'optimizer': 'adam',
            'epochs': 30,
            'patience': 10
        }
        
        dropout_rates = [0.3, 0.5, 0.7]
        dropout_results = []
        
        for dropout in dropout_rates:
            config = base_config.copy()
            config['dropout_rate'] = dropout
            
            result = self.run_single_experiment(config, f"dropout_{dropout}")
            if 'error' not in result:
                dropout_results.append(result)
                self.experiment_results.append(result)
        
        return dropout_results
    
    def run_architecture_analysis(self):
        """
        Compare different CNN architectures
        """
        print("\n" + "="*50)
        print("ARCHITECTURE ANALYSIS")
        print("="*50)
        
        base_config = {
            'batch_size': 32,
            'learning_rate': 0.001,
            'dropout_rate': 0.5,
            'l2_reg': 1e-4,
            'optimizer': 'adam',
            'epochs': 30,
            'patience': 10
        }
        
        architectures = ['basic', 'advanced', 'resnet', 'attention']
        arch_results = []
        
        for arch in architectures:
            config = base_config.copy()
            config['architecture'] = arch
            
            result = self.run_single_experiment(config, f"arch_{arch}")
            if 'error' not in result:
                arch_results.append(result)
                self.experiment_results.append(result)
        
        return arch_results
    
    def run_regularization_analysis(self):
        """
        Analyze the effect of L2 regularization
        """
        print("\n" + "="*50)
        print("L2 REGULARIZATION ANALYSIS")
        print("="*50)
        
        base_config = {
            'batch_size': 32,
            'learning_rate': 0.001,
            'dropout_rate': 0.5,
            'architecture': 'basic',
            'optimizer': 'adam',
            'epochs': 30,
            'patience': 10
        }
        
        l2_values = [1e-5, 1e-4, 1e-3]
        l2_results = []
        
        for l2_reg in l2_values:
            config = base_config.copy()
            config['l2_reg'] = l2_reg
            
            result = self.run_single_experiment(config, f"l2_{l2_reg}")
            if 'error' not in result:
                l2_results.append(result)
                self.experiment_results.append(result)
        
        return l2_results
    
    def run_optimizer_analysis(self):
        """
        Compare different optimizers
        """
        print("\n" + "="*50)
        print("OPTIMIZER ANALYSIS")
        print("="*50)
        
        base_config = {
            'batch_size': 32,
            'learning_rate': 0.001,
            'dropout_rate': 0.5,
            'l2_reg': 1e-4,
            'architecture': 'basic',
            'epochs': 30,
            'patience': 10
        }
        
        optimizers = ['adam', 'sgd', 'rmsprop']
        optimizer_results = []
        
        for optimizer in optimizers:
            config = base_config.copy()
            config['optimizer'] = optimizer
            
            result = self.run_single_experiment(config, f"opt_{optimizer}")
            if 'error' not in result:
                optimizer_results.append(result)
                self.experiment_results.append(result)
        
        return optimizer_results
    
    def run_comprehensive_analysis(self):
        """
        Run comprehensive hyperparameter analysis
        """
        print("Starting comprehensive hyperparameter analysis...")
        
        # Run individual analyses
        self.run_batch_size_analysis()
        self.run_learning_rate_analysis()
        self.run_dropout_analysis()
        self.run_architecture_analysis()
        self.run_regularization_analysis()
        self.run_optimizer_analysis()
        
        print(f"\nCompleted {len(self.experiment_results)} experiments")
        
        # Find best models
        self.find_best_models()
        
        # Save results
        self.save_results()
        
        return self.experiment_results
    
    def find_best_models(self):
        """
        Find best models based on different criteria
        """
        if not self.experiment_results:
            return
        
        # Filter successful experiments
        successful_experiments = [exp for exp in self.experiment_results if 'error' not in exp]
        
        if not successful_experiments:
            print("No successful experiments found")
            return
        
        # Best by accuracy
        best_accuracy = max(successful_experiments, 
                           key=lambda x: x['results']['accuracy'])
        self.best_models['accuracy'] = best_accuracy
        
        # Best by F1-score
        best_f1 = max(successful_experiments,
                     key=lambda x: x['results']['f1_macro'])
        self.best_models['f1_macro'] = best_f1
        
        # Best by training efficiency (accuracy per time)
        best_efficiency = max(successful_experiments,
                             key=lambda x: x['results']['accuracy'] / (x['training_time'] / 60))
        self.best_models['efficiency'] = best_efficiency
        
        # Best by validation accuracy
        best_val_acc = max(successful_experiments,
                          key=lambda x: x['best_val_accuracy'])
        self.best_models['val_accuracy'] = best_val_acc
        
        print("\nBest Models Found:")
        print("-" * 30)
        for criterion, model in self.best_models.items():
            print(f"Best {criterion}: {model['experiment_name']} "
                  f"(Test Acc: {model['results']['accuracy']:.4f})")
    
    def plot_hyperparameter_comparison(self, parameter, save_path=None):
        """
        Plot comparison of a specific hyperparameter
        """
        if not self.experiment_results:
            print("No experiment results available")
            return
        
        # Filter experiments that varied this parameter
        param_experiments = []
        param_values = []
        accuracies = []
        f1_scores = []
        training_times = []
        
        for exp in self.experiment_results:
            if 'error' not in exp and parameter in exp['experiment_name']:
                param_experiments.append(exp)
                # Extract parameter value from config
                if parameter in exp['config']:
                    param_values.append(exp['config'][parameter])
                else:
                    # Extract from experiment name
                    param_values.append(exp['experiment_name'].split('_')[-1])
                
                accuracies.append(exp['results']['accuracy'])
                f1_scores.append(exp['results']['f1_macro'])
                training_times.append(exp['training_time'] / 60)  # Convert to minutes
        
        if not param_experiments:
            print(f"No experiments found for parameter: {parameter}")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy comparison
        axes[0, 0].bar(range(len(param_values)), accuracies, color='skyblue', alpha=0.7)
        axes[0, 0].set_title(f'Test Accuracy vs {parameter.capitalize()}')
        axes[0, 0].set_xlabel(parameter.capitalize())
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xticks(range(len(param_values)))
        axes[0, 0].set_xticklabels(param_values, rotation=45)
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # F1-score comparison
        axes[0, 1].bar(range(len(param_values)), f1_scores, color='lightcoral', alpha=0.7)
        axes[0, 1].set_title(f'F1-Score vs {parameter.capitalize()}')
        axes[0, 1].set_xlabel(parameter.capitalize())
        axes[0, 1].set_ylabel('F1-Score (Macro)')
        axes[0, 1].set_xticks(range(len(param_values)))
        axes[0, 1].set_xticklabels(param_values, rotation=45)
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Training time comparison
        axes[1, 0].bar(range(len(param_values)), training_times, color='lightgreen', alpha=0.7)
        axes[1, 0].set_title(f'Training Time vs {parameter.capitalize()}')
        axes[1, 0].set_xlabel(parameter.capitalize())
        axes[1, 0].set_ylabel('Training Time (minutes)')
        axes[1, 0].set_xticks(range(len(param_values)))
        axes[1, 0].set_xticklabels(param_values, rotation=45)
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Accuracy vs Training time scatter
        axes[1, 1].scatter(training_times, accuracies, c='purple', alpha=0.7, s=100)
        axes[1, 1].set_title(f'Accuracy vs Training Time ({parameter.capitalize()})')
        axes[1, 1].set_xlabel('Training Time (minutes)')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].grid(alpha=0.3)
        
        # Add labels for scatter plot
        for i, param_val in enumerate(param_values):
            axes[1, 1].annotate(str(param_val), (training_times[i], accuracies[i]), 
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"{parameter.capitalize()} comparison plot saved to {save_path}")
        
        plt.show()
    
    def plot_all_experiments_summary(self, save_path=None):
        """
        Plot summary of all experiments
        """
        if not self.experiment_results:
            print("No experiment results available")
            return
        
        successful_experiments = [exp for exp in self.experiment_results if 'error' not in exp]
        
        if not successful_experiments:
            print("No successful experiments found")
            return
        
        # Extract data
        exp_names = [exp['experiment_name'] for exp in successful_experiments]
        accuracies = [exp['results']['accuracy'] for exp in successful_experiments]
        f1_scores = [exp['results']['f1_macro'] for exp in successful_experiments]
        training_times = [exp['training_time'] / 60 for exp in successful_experiments]
        val_accuracies = [exp['best_val_accuracy'] for exp in successful_experiments]
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        
        # Test accuracy
        bars1 = axes[0, 0].bar(range(len(exp_names)), accuracies, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Test Accuracy - All Experiments')
        axes[0, 0].set_xlabel('Experiments')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xticks(range(len(exp_names)))
        axes[0, 0].set_xticklabels(exp_names, rotation=45, ha='right')
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, acc in zip(bars1, accuracies):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                           f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
        
        # F1-score
        bars2 = axes[0, 1].bar(range(len(exp_names)), f1_scores, color='lightcoral', alpha=0.7)
        axes[0, 1].set_title('F1-Score (Macro) - All Experiments')
        axes[0, 1].set_xlabel('Experiments')
        axes[0, 1].set_ylabel('F1-Score')
        axes[0, 1].set_xticks(range(len(exp_names)))
        axes[0, 1].set_xticklabels(exp_names, rotation=45, ha='right')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Training time
        bars3 = axes[1, 0].bar(range(len(exp_names)), training_times, color='lightgreen', alpha=0.7)
        axes[1, 0].set_title('Training Time - All Experiments')
        axes[1, 0].set_xlabel('Experiments')
        axes[1, 0].set_ylabel('Training Time (minutes)')
        axes[1, 0].set_xticks(range(len(exp_names)))
        axes[1, 0].set_xticklabels(exp_names, rotation=45, ha='right')
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Validation vs Test accuracy
        axes[1, 1].scatter(val_accuracies, accuracies, c='purple', alpha=0.7, s=100)
        axes[1, 1].plot([min(val_accuracies), max(val_accuracies)], 
                       [min(val_accuracies), max(val_accuracies)], 'r--', alpha=0.5)
        axes[1, 1].set_title('Test vs Validation Accuracy')
        axes[1, 1].set_xlabel('Best Validation Accuracy')
        axes[1, 1].set_ylabel('Test Accuracy')
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"All experiments summary saved to {save_path}")
        
        plt.show()
    
    def save_results(self):
        """
        Save all experiment results to files
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save experiment results
        results_file = self.results_dir / f"experiment_results_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(self.experiment_results, f, indent=2, default=str)
        
        # Save best models
        best_models_file = self.results_dir / f"best_models_{timestamp}.json"
        with open(best_models_file, 'w') as f:
            json.dump(self.best_models, f, indent=2, default=str)
        
        # Create summary DataFrame and save as CSV
        if self.experiment_results:
            summary_data = []
            for exp in self.experiment_results:
                if 'error' not in exp:
                    row = {
                        'experiment_name': exp['experiment_name'],
                        'architecture': exp['config']['architecture'],
                        'batch_size': exp['config']['batch_size'],
                        'learning_rate': exp['config']['learning_rate'],
                        'dropout_rate': exp['config']['dropout_rate'],
                        'l2_reg': exp['config']['l2_reg'],
                        'optimizer': exp['config']['optimizer'],
                        'test_accuracy': exp['results']['accuracy'],
                        'f1_macro': exp['results']['f1_macro'],
                        'training_time_min': exp['training_time'] / 60,
                        'total_epochs': exp['total_epochs'],
                        'best_val_accuracy': exp['best_val_accuracy']
                    }
                    summary_data.append(row)
            
            summary_df = pd.DataFrame(summary_data)
            summary_file = self.results_dir / f"experiment_summary_{timestamp}.csv"
            summary_df.to_csv(summary_file, index=False)
            
            print(f"Results saved to {self.results_dir}")
            print(f"- Detailed results: {results_file}")
            print(f"- Best models: {best_models_file}")
            print(f"- Summary CSV: {summary_file}")
    
    def generate_analysis_report(self):
        """
        Generate comprehensive analysis report
        """
        if not self.experiment_results:
            print("No experiment results available for report generation")
            return
        
        successful_experiments = [exp for exp in self.experiment_results if 'error' not in exp]
        
        print("\n" + "="*60)
        print("HYPERPARAMETER ANALYSIS REPORT")
        print("="*60)
        
        print(f"Total experiments conducted: {len(self.experiment_results)}")
        print(f"Successful experiments: {len(successful_experiments)}")
        print(f"Failed experiments: {len(self.experiment_results) - len(successful_experiments)}")
        
        if successful_experiments:
            accuracies = [exp['results']['accuracy'] for exp in successful_experiments]
            training_times = [exp['training_time'] / 60 for exp in successful_experiments]
            
            print(f"\nAccuracy Statistics:")
            print(f"- Mean: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
            print(f"- Best: {np.max(accuracies):.4f}")
            print(f"- Worst: {np.min(accuracies):.4f}")
            
            print(f"\nTraining Time Statistics:")
            print(f"- Mean: {np.mean(training_times):.2f} ± {np.std(training_times):.2f} minutes")
            print(f"- Fastest: {np.min(training_times):.2f} minutes")
            print(f"- Slowest: {np.max(training_times):.2f} minutes")
            
            if self.best_models:
                print(f"\nBest Models Summary:")
                for criterion, model in self.best_models.items():
                    print(f"- Best {criterion}: {model['experiment_name']} "
                          f"(Accuracy: {model['results']['accuracy']:.4f})")

# Example usage
if __name__ == "__main__":
    print("Hyperparameter analysis system ready!")
    print("This module should be used with data_loader and other components.")
