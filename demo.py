#!/usr/bin/env python3
"""
Demonstration Script for Sign Language Digit Recognition System
This script provides a quick demo of the system capabilities
"""

import os
import sys
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path to import our modules
sys.path.append(str(Path(__file__).parent))

try:
    from data_loader import SignLanguageDataLoader
    from cnn_models import CNNModelBuilder
    from evaluation_metrics import ModelEvaluator
    from visualization import SignLanguageVisualizer
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Make sure all required files are in the current directory")
    sys.exit(1)

def demo_data_loading():
    """
    Demonstrate data loading capabilities
    """
    print("\n🎯 DEMO: Data Loading and Preprocessing")
    print("-" * 50)
    
    # Initialize data loader
    loader = SignLanguageDataLoader(data_dir='demo_data')
    
    # Load sample data
    print("Creating sample dataset...")
    success = loader.load_or_create_data(use_sample=True)
    
    if success:
        print("✅ Data loaded successfully!")
        print(f"   📊 Training samples: {len(loader.X_train)}")
        print(f"   📊 Validation samples: {len(loader.X_val)}")
        print(f"   📊 Test samples: {len(loader.X_test)}")
        print(f"   📊 Image shape: {loader.X_train.shape[1:]}")
        
        return loader
    else:
        print("❌ Failed to load data")
        return None

def demo_model_building():
    """
    Demonstrate model building capabilities
    """
    print("\n🏗️ DEMO: CNN Model Building")
    print("-" * 50)
    
    # Initialize model builder
    builder = CNNModelBuilder()
    
    # Build different architectures
    architectures = ['basic', 'advanced', 'resnet', 'attention']
    models = {}
    
    for arch in architectures:
        print(f"Building {arch} CNN...")
        try:
            model = builder.get_model(arch, dropout_rate=0.5, l2_reg=1e-4)
            model = builder.compile_model(model, learning_rate=0.001)
            models[arch] = model
            
            total_params = model.count_params()
            trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
            
            print(f"   ✅ {arch.capitalize()} CNN: {total_params:,} total params, {trainable_params:,} trainable")
            
        except Exception as e:
            print(f"   ❌ Failed to build {arch} model: {e}")
    
    return models

def demo_training():
    """
    Demonstrate training process with a simple model
    """
    print("\n🚀 DEMO: Model Training")
    print("-" * 50)
    
    # Load data
    loader = demo_data_loading()
    if not loader:
        return None
    
    # Build simple model
    print("Building basic CNN for training demo...")
    builder = CNNModelBuilder()
    model = builder.get_model('basic', dropout_rate=0.3, l2_reg=1e-4)
    model = builder.compile_model(model, learning_rate=0.01)
    
    # Get callbacks
    callbacks = builder.get_callbacks(patience=5, reduce_lr_patience=3)
    
    # Train for just a few epochs (demo purposes)
    print("Training model for 5 epochs (demo)...")
    start_time = time.time()
    
    try:
        history = model.fit(
            loader.X_train,
            loader.y_train,
            batch_size=32,
            epochs=5,
            validation_data=(loader.X_val, loader.y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        training_time = time.time() - start_time
        print(f"✅ Training completed in {training_time:.2f} seconds!")
        
        # Quick evaluation
        print("Evaluating on test set...")
        test_loss, test_acc = model.evaluate(loader.X_test, loader.y_test, verbose=0)
        print(f"   📈 Test accuracy: {test_acc:.4f}")
        print(f"   📉 Test loss: {test_loss:.4f}")
        
        return model, history, loader
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return None

def demo_evaluation():
    """
    Demonstrate evaluation and visualization
    """
    print("\n📊 DEMO: Model Evaluation and Visualization")
    print("-" * 50)
    
    # Train a model first
    training_result = demo_training()
    if not training_result:
        print("⚠️ Skipping evaluation demo due to training failure")
        return
    
    model, history, loader = training_result
    
    # Initialize evaluator and visualizer
    evaluator = ModelEvaluator()
    visualizer = SignLanguageVisualizer(save_dir='demo_results')
    
    # Create demo results directory
    Path('demo_results').mkdir(exist_ok=True)
    
    try:
        # Comprehensive evaluation
        print("Performing comprehensive evaluation...")
        results = evaluator.evaluate_model(model, loader.X_test, loader.y_test)
        
        print("✅ Evaluation completed!")
        print(f"   📈 Accuracy: {results['accuracy']:.4f}")
        print(f"   📈 F1-Score (Macro): {results['f1_macro']:.4f}")
        print(f"   📈 Precision (Macro): {results['precision_macro']:.4f}")
        print(f"   📈 Recall (Macro): {results['recall_macro']:.4f}")
        
        # Generate visualizations
        print("Generating visualizations...")
        
        # Confusion matrix
        evaluator.plot_confusion_matrix(
            results, 
            save_path='demo_results/demo_confusion_matrix.png'
        )
        
        # Training history
        evaluator.plot_training_history(
            history,
            save_path='demo_results/demo_training_history.png'
        )
        
        # Sample predictions
        evaluator.plot_prediction_samples(
            model, loader.X_test, loader.y_test,
            num_samples=16,
            save_path='demo_results/demo_predictions.png'
        )
        
        # Dataset overview
        visualizer.plot_dataset_overview(
            loader,
            save_path='demo_results/demo_dataset_overview.png'
        )
        
        print("✅ Visualizations saved to demo_results/")
        
        return results
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def demo_complete_system():
    """
    Demonstrate the complete system workflow
    """
    print("\n🎯 COMPLETE SYSTEM DEMONSTRATION")
    print("=" * 60)
    print("This demo shows the key components of the sign language recognition system")
    
    # Data loading demo
    loader = demo_data_loading()
    if not loader:
        print("❌ Demo terminated due to data loading failure")
        return
    
    # Model building demo
    models = demo_model_building()
    if not models:
        print("❌ Demo terminated due to model building failure")
        return
    
    # Evaluation demo
    results = demo_evaluation()
    
    print("\n🎉 DEMO COMPLETED!")
    print("=" * 60)
    
    if results:
        print("✅ All components working correctly!")
        print(f"📊 Demo results saved in: demo_results/")
        print("🔍 Check the generated plots and metrics")
    else:
        print("⚠️ Some components had issues, but basic functionality works")
    
    print("\nNext steps:")
    print("1. Run complete analysis: python main_analysis.py --use_sample_data --quick_mode")
    print("2. Or use the interactive runner: python run_analysis.py")
    print("3. Generate technical report: python report_generator.py")

def cleanup_demo_files():
    """
    Clean up demo files
    """
    try:
        import shutil
        demo_dirs = ['demo_data', 'demo_results']
        for demo_dir in demo_dirs:
            if Path(demo_dir).exists():
                shutil.rmtree(demo_dir)
                print(f"🧹 Cleaned up {demo_dir}/")
    except Exception as e:
        print(f"⚠️ Could not clean up demo files: {e}")

def main():
    """
    Main demo function
    """
    print("🌟 Sign Language Digit Recognition - System Demo")
    print("=" * 60)
    print("This demonstration shows the key capabilities of the system:")
    print("• Data loading and preprocessing")
    print("• Multiple CNN architecture building")  
    print("• Model training and evaluation")
    print("• Comprehensive visualization")
    print("=" * 60)
    
    # Check TensorFlow
    try:
        import tensorflow as tf
        print(f"📦 TensorFlow version: {tf.__version__}")
        
        # Check for GPU
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            print(f"🎯 Found {len(gpus)} GPU(s)")
        else:
            print("💻 Running on CPU")
    except ImportError:
        print("❌ TensorFlow not found! Please install: pip install tensorflow")
        return
    
    # Run demo
    start_time = time.time()
    
    try:
        demo_complete_system()
        
        total_time = time.time() - start_time
        print(f"\n⏱️ Total demo time: {total_time:.2f} seconds")
        
        # Ask about cleanup
        cleanup = input("\n🧹 Clean up demo files? (y/N): ").strip().lower()
        if cleanup in ['y', 'yes']:
            cleanup_demo_files()
        
    except KeyboardInterrupt:
        print("\n\n👋 Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
