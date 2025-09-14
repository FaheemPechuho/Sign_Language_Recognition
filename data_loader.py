"""
Data loading and preprocessing utilities for Sign Language Digit Recognition
"""
import os
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import requests
import zipfile
from tqdm import tqdm

class SignLanguageDataLoader:
    """
    Class for loading and preprocessing sign language digit dataset
    """
    
    def __init__(self, data_dir='data', image_size=(64, 64)):
        """
        Initialize the data loader
        
        Args:
            data_dir (str): Directory to store/load data
            image_size (tuple): Target image size for preprocessing
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_val = None
        self.y_val = None
        self.class_names = [str(i) for i in range(10)]  # Digits 0-9
        
        # Create data directory if it doesn't exist
        self.data_dir.mkdir(exist_ok=True)
    
    def download_dataset(self):
        """
        Download the sign language dataset from Kaggle
        Note: This requires Kaggle API credentials
        """
        try:
            import kaggle
            print("Downloading Sign Language Digits Dataset from Kaggle...")
            kaggle.api.dataset_download_files(
                'ardamavi/sign-language-digits-dataset',
                path=str(self.data_dir),
                unzip=True
            )
            print("Dataset downloaded successfully!")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please download manually from: https://www.kaggle.com/ardamavi/sign-language-digits-dataset")
            return False
        return True
    
    def load_data_from_csv(self):
        """
        Load data from CSV files (X.csv and Y.csv)
        """
        try:
            # Look for CSV files in the data directory
            x_file = None
            y_file = None
            
            for file_path in self.data_dir.rglob("*.csv"):
                if 'X' in file_path.name.upper():
                    x_file = file_path
                elif 'Y' in file_path.name.upper():
                    y_file = file_path
            
            if x_file and y_file:
                print(f"Loading data from {x_file} and {y_file}")
                
                # Load features and labels
                X = np.array(pd.read_csv(x_file, header=None))
                y = np.array(pd.read_csv(y_file, header=None)).flatten()
                
                # Reshape X to image format (assuming 64x64 images)
                X = X.reshape(-1, 64, 64, 1)
                
                print(f"Loaded {X.shape[0]} samples with shape {X.shape[1:]}")
                print(f"Labels shape: {y.shape}")
                print(f"Unique classes: {np.unique(y)}")
                
                return X, y
            else:
                raise FileNotFoundError("Could not find X.csv and Y.csv files")
                
        except Exception as e:
            print(f"Error loading CSV data: {e}")
            return None, None
    
    def load_data_from_images(self):
        """
        Load data from image directories (alternative method)
        """
        images = []
        labels = []
        
        # Look for image directories
        for class_dir in self.data_dir.iterdir():
            if class_dir.is_dir() and class_dir.name.isdigit():
                class_label = int(class_dir.name)
                
                for img_file in class_dir.glob("*.jpg"):
                    img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, self.image_size)
                        images.append(img)
                        labels.append(class_label)
        
        if images:
            X = np.array(images).reshape(-1, self.image_size[0], self.image_size[1], 1)
            y = np.array(labels)
            return X, y
        else:
            return None, None
    
    def preprocess_data(self, X, y, normalize=True, validation_split=0.2, test_split=0.2):
        """
        Preprocess the loaded data
        
        Args:
            X: Input features
            y: Labels
            normalize: Whether to normalize pixel values
            validation_split: Proportion of data for validation
            test_split: Proportion of data for testing
        """
        print("Preprocessing data...")
        
        # Normalize pixel values to [0, 1]
        if normalize:
            X = X.astype('float32') / 255.0
            print("Data normalized to [0, 1] range")
        
        # Convert labels to categorical
        y_categorical = to_categorical(y, num_classes=10)
        
        # Split data into train, validation, and test sets
        # First split: separate test set
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y_categorical, test_size=test_split, stratify=y, random_state=42
        )
        
        # Second split: separate validation set from remaining data
        val_size = validation_split / (1 - test_split)  # Adjust validation size
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, stratify=np.argmax(y_temp, axis=1), random_state=42
        )
        
        print(f"Train set: {self.X_train.shape[0]} samples")
        print(f"Validation set: {self.X_val.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    def create_sample_dataset(self, num_samples_per_class=100):
        """
        Create a sample dataset for testing purposes
        """
        print("Creating sample dataset for testing...")
        
        # Generate synthetic data for demonstration
        X = []
        y = []
        
        np.random.seed(42)
        for digit in range(10):
            for _ in range(num_samples_per_class):
                # Create a simple pattern for each digit
                img = np.random.rand(64, 64) * 0.3  # Base noise
                
                # Add some digit-specific patterns
                center_x, center_y = 32, 32
                radius = 15 + digit * 2
                
                # Create circular pattern
                y_coords, x_coords = np.ogrid[:64, :64]
                mask = (x_coords - center_x) ** 2 + (y_coords - center_y) ** 2 <= radius ** 2
                img[mask] = 0.8 + np.random.rand(np.sum(mask)) * 0.2
                
                X.append(img)
                y.append(digit)
        
        X = np.array(X).reshape(-1, 64, 64, 1)
        y = np.array(y)
        
        print(f"Created sample dataset with {X.shape[0]} images")
        return X, y
    
    def visualize_samples(self, num_samples=20, save_path=None):
        """
        Visualize sample images from each class
        """
        if self.X_train is None:
            print("No data loaded. Please load data first.")
            return
        
        fig, axes = plt.subplots(2, 10, figsize=(15, 6))
        fig.suptitle('Sample Images from Sign Language Digit Dataset', fontsize=16)
        
        for digit in range(10):
            # Find samples for this digit
            digit_indices = np.where(np.argmax(self.y_train, axis=1) == digit)[0]
            
            if len(digit_indices) >= 2:
                # Show 2 samples per digit
                for row in range(2):
                    idx = digit_indices[row % len(digit_indices)]
                    img = self.X_train[idx].reshape(64, 64)
                    
                    axes[row, digit].imshow(img, cmap='gray')
                    axes[row, digit].set_title(f'Digit {digit}')
                    axes[row, digit].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Sample visualization saved to {save_path}")
        
        plt.show()
    
    def get_class_distribution(self):
        """
        Get the distribution of classes in the dataset
        """
        if self.y_train is None:
            print("No data loaded. Please load data first.")
            return None
        
        train_dist = np.bincount(np.argmax(self.y_train, axis=1))
        val_dist = np.bincount(np.argmax(self.y_val, axis=1))
        test_dist = np.bincount(np.argmax(self.y_test, axis=1))
        
        distribution_df = pd.DataFrame({
            'Class': range(10),
            'Train': train_dist,
            'Validation': val_dist,
            'Test': test_dist
        })
        
        return distribution_df
    
    def plot_class_distribution(self, save_path=None):
        """
        Plot the distribution of classes
        """
        dist_df = self.get_class_distribution()
        if dist_df is None:
            return
        
        plt.figure(figsize=(12, 6))
        
        # Plot distribution
        x = np.arange(10)
        width = 0.25
        
        plt.bar(x - width, dist_df['Train'], width, label='Train', alpha=0.8)
        plt.bar(x, dist_df['Validation'], width, label='Validation', alpha=0.8)
        plt.bar(x + width, dist_df['Test'], width, label='Test', alpha=0.8)
        
        plt.xlabel('Digit Class')
        plt.ylabel('Number of Samples')
        plt.title('Class Distribution in Sign Language Digit Dataset')
        plt.xticks(x, [str(i) for i in range(10)])
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Class distribution plot saved to {save_path}")
        
        plt.show()
    
    def load_or_create_data(self, use_sample=False):
        """
        Load data from various sources or create sample data
        """
        X, y = None, None
        
        if use_sample:
            X, y = self.create_sample_dataset()
        else:
            # Try to load from CSV files first
            X, y = self.load_data_from_csv()
            
            # If CSV loading fails, try image directories
            if X is None:
                X, y = self.load_data_from_images()
            
            # If both fail, try to download dataset
            if X is None:
                if self.download_dataset():
                    X, y = self.load_data_from_csv()
                    if X is None:
                        X, y = self.load_data_from_images()
        
        if X is None:
            print("Could not load data from any source. Creating sample dataset...")
            X, y = self.create_sample_dataset()
        
        # Preprocess the data
        self.preprocess_data(X, y)
        
        print("Data loading and preprocessing completed!")
        return True

# Example usage
if __name__ == "__main__":
    # Initialize data loader
    loader = SignLanguageDataLoader()
    
    # Load or create data (use sample data for testing)
    loader.load_or_create_data(use_sample=True)
    
    # Visualize samples
    loader.visualize_samples()
    
    # Plot class distribution
    loader.plot_class_distribution()
    
    print("Data loader testing completed!")
