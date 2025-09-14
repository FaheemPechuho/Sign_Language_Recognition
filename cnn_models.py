"""
CNN Model architectures for Sign Language Digit Recognition
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, GlobalAveragePooling2D, 
    Dense, Dropout, Flatten, BatchNormalization,
    Input, Activation, Add, multiply
)
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
    LearningRateScheduler, CSVLogger
)
import numpy as np
import matplotlib.pyplot as plt

class CNNModelBuilder:
    """
    Class for building and managing CNN models for sign language recognition
    """
    
    def __init__(self, input_shape=(64, 64, 1), num_classes=10):
        """
        Initialize the model builder
        
        Args:
            input_shape: Shape of input images
            num_classes: Number of classes (digits 0-9)
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        
    def build_basic_cnn(self, dropout_rate=0.5, l2_reg=1e-4):
        """
        Build a basic CNN architecture
        """
        model = Sequential([
            # First Convolutional Block
            Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape,
                  kernel_regularizer=regularizers.l2(l2_reg)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(dropout_rate/2),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), activation='relu',
                  kernel_regularizer=regularizers.l2(l2_reg)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(dropout_rate/2),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), activation='relu',
                  kernel_regularizer=regularizers.l2(l2_reg)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(dropout_rate),
            
            # Dense Layers
            Flatten(),
            Dense(256, activation='relu',
                 kernel_regularizer=regularizers.l2(l2_reg)),
            Dropout(dropout_rate),
            Dense(128, activation='relu',
                 kernel_regularizer=regularizers.l2(l2_reg)),
            Dropout(dropout_rate),
            Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_advanced_cnn(self, dropout_rate=0.5, l2_reg=1e-4):
        """
        Build an advanced CNN architecture with more layers
        """
        model = Sequential([
            # First Block
            Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape,
                  kernel_regularizer=regularizers.l2(l2_reg)),
            Conv2D(32, (3, 3), activation='relu',
                  kernel_regularizer=regularizers.l2(l2_reg)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(dropout_rate/4),
            
            # Second Block
            Conv2D(64, (3, 3), activation='relu',
                  kernel_regularizer=regularizers.l2(l2_reg)),
            Conv2D(64, (3, 3), activation='relu',
                  kernel_regularizer=regularizers.l2(l2_reg)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(dropout_rate/3),
            
            # Third Block
            Conv2D(128, (3, 3), activation='relu',
                  kernel_regularizer=regularizers.l2(l2_reg)),
            Conv2D(128, (3, 3), activation='relu',
                  kernel_regularizer=regularizers.l2(l2_reg)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(dropout_rate/2),
            
            # Fourth Block
            Conv2D(256, (3, 3), activation='relu',
                  kernel_regularizer=regularizers.l2(l2_reg)),
            BatchNormalization(),
            GlobalAveragePooling2D(),
            Dropout(dropout_rate),
            
            # Dense Layers
            Dense(512, activation='relu',
                 kernel_regularizer=regularizers.l2(l2_reg)),
            Dropout(dropout_rate),
            Dense(256, activation='relu',
                 kernel_regularizer=regularizers.l2(l2_reg)),
            Dropout(dropout_rate),
            Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_residual_block(self, x, filters, kernel_size=3, stride=1):
        """
        Build a residual block for ResNet-like architecture
        """
        shortcut = x
        
        # First conv layer
        x = Conv2D(filters, kernel_size, strides=stride, padding='same')(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        
        # Second conv layer
        x = Conv2D(filters, kernel_size, strides=1, padding='same')(x)
        x = BatchNormalization()(x)
        
        # Adjust shortcut if needed
        if stride != 1 or shortcut.shape[-1] != filters:
            shortcut = Conv2D(filters, 1, strides=stride, padding='same')(shortcut)
            shortcut = BatchNormalization()(shortcut)
        
        # Add residual connection
        x = Add()([x, shortcut])
        x = Activation('relu')(x)
        
        return x
    
    def build_resnet_cnn(self, dropout_rate=0.5, l2_reg=1e-4):
        """
        Build a ResNet-inspired CNN architecture
        """
        inputs = Input(shape=self.input_shape)
        
        # Initial conv layer
        x = Conv2D(32, 7, strides=2, padding='same',
                  kernel_regularizer=regularizers.l2(l2_reg))(inputs)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = MaxPooling2D(3, strides=2, padding='same')(x)
        
        # Residual blocks
        x = self.build_residual_block(x, 32)
        x = self.build_residual_block(x, 32)
        x = Dropout(dropout_rate/4)(x)
        
        x = self.build_residual_block(x, 64, stride=2)
        x = self.build_residual_block(x, 64)
        x = Dropout(dropout_rate/3)(x)
        
        x = self.build_residual_block(x, 128, stride=2)
        x = self.build_residual_block(x, 128)
        x = Dropout(dropout_rate/2)(x)
        
        # Global average pooling and final layers
        x = GlobalAveragePooling2D()(x)
        x = Dropout(dropout_rate)(x)
        x = Dense(256, activation='relu',
                 kernel_regularizer=regularizers.l2(l2_reg))(x)
        x = Dropout(dropout_rate)(x)
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        return model
    
    def build_attention_cnn(self, dropout_rate=0.5, l2_reg=1e-4):
        """
        Build CNN with attention mechanism
        """
        inputs = Input(shape=self.input_shape)
        
        # Convolutional layers
        x = Conv2D(32, (3, 3), activation='relu', padding='same',
                  kernel_regularizer=regularizers.l2(l2_reg))(inputs)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        x = Dropout(dropout_rate/4)(x)
        
        x = Conv2D(64, (3, 3), activation='relu', padding='same',
                  kernel_regularizer=regularizers.l2(l2_reg))(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        x = Dropout(dropout_rate/3)(x)
        
        x = Conv2D(128, (3, 3), activation='relu', padding='same',
                  kernel_regularizer=regularizers.l2(l2_reg))(x)
        x = BatchNormalization()(x)
        
        # Attention mechanism
        attention = Conv2D(1, (1, 1), activation='sigmoid', padding='same')(x)
        x = multiply([x, attention])
        
        x = MaxPooling2D((2, 2))(x)
        x = Dropout(dropout_rate/2)(x)
        
        # Final layers
        x = GlobalAveragePooling2D()(x)
        x = Dense(256, activation='relu',
                 kernel_regularizer=regularizers.l2(l2_reg))(x)
        x = Dropout(dropout_rate)(x)
        x = Dense(128, activation='relu',
                 kernel_regularizer=regularizers.l2(l2_reg))(x)
        x = Dropout(dropout_rate)(x)
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        return model
    
    def get_model(self, architecture='basic', **kwargs):
        """
        Get a model based on architecture type
        
        Args:
            architecture: Type of architecture ('basic', 'advanced', 'resnet', 'attention')
            **kwargs: Additional arguments for model building
        """
        if architecture == 'basic':
            return self.build_basic_cnn(**kwargs)
        elif architecture == 'advanced':
            return self.build_advanced_cnn(**kwargs)
        elif architecture == 'resnet':
            return self.build_resnet_cnn(**kwargs)
        elif architecture == 'attention':
            return self.build_attention_cnn(**kwargs)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
    
    def compile_model(self, model, optimizer='adam', learning_rate=0.001, 
                     loss='categorical_crossentropy', metrics=['accuracy']):
        """
        Compile the model with specified parameters
        """
        # Create optimizer
        if optimizer == 'adam':
            opt = Adam(learning_rate=learning_rate)
        elif optimizer == 'sgd':
            opt = SGD(learning_rate=learning_rate, momentum=0.9)
        elif optimizer == 'rmsprop':
            opt = RMSprop(learning_rate=learning_rate)
        else:
            opt = optimizer
        
        model.compile(
            optimizer=opt,
            loss=loss,
            metrics=metrics
        )
        
        return model
    
    def get_callbacks(self, patience=10, reduce_lr_patience=5, 
                     min_lr=1e-7, checkpoint_path=None):
        """
        Get training callbacks
        """
        callbacks = []
        
        # Early stopping
        early_stop = EarlyStopping(
            monitor='val_accuracy',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stop)
        
        # Reduce learning rate on plateau
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=min_lr,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # Model checkpoint
        if checkpoint_path:
            checkpoint = ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
            callbacks.append(checkpoint)
        
        return callbacks

class HyperparameterConfig:
    """
    Configuration class for hyperparameters
    """
    
    def __init__(self):
        """Initialize default hyperparameter ranges"""
        self.batch_sizes = [16, 32, 64, 128]
        self.learning_rates = [0.0001, 0.001, 0.01]
        self.dropout_rates = [0.3, 0.5, 0.7]
        self.l2_regularizations = [1e-5, 1e-4, 1e-3]
        self.architectures = ['basic', 'advanced', 'resnet', 'attention']
        self.optimizers = ['adam', 'sgd', 'rmsprop']
        
    def get_config_combinations(self, num_configs=10):
        """
        Generate random combinations of hyperparameters for tuning
        """
        configs = []
        np.random.seed(42)
        
        for _ in range(num_configs):
            config = {
                'batch_size': np.random.choice(self.batch_sizes),
                'learning_rate': np.random.choice(self.learning_rates),
                'dropout_rate': np.random.choice(self.dropout_rates),
                'l2_reg': np.random.choice(self.l2_regularizations),
                'architecture': np.random.choice(self.architectures),
                'optimizer': np.random.choice(self.optimizers),
                'epochs': np.random.randint(20, 51),  # 20-50 epochs
                'patience': np.random.randint(5, 16)  # 5-15 patience
            }
            configs.append(config)
        
        return configs
    
    def get_systematic_configs(self):
        """
        Generate systematic configurations for thorough analysis
        """
        base_config = {
            'batch_size': 32,
            'learning_rate': 0.001,
            'dropout_rate': 0.5,
            'l2_reg': 1e-4,
            'architecture': 'basic',
            'optimizer': 'adam',
            'epochs': 30,
            'patience': 10
        }
        
        configs = []
        
        # Batch size analysis
        for batch_size in self.batch_sizes:
            config = base_config.copy()
            config['batch_size'] = batch_size
            config['name'] = f'batch_{batch_size}'
            configs.append(config)
        
        # Learning rate analysis
        for lr in self.learning_rates:
            config = base_config.copy()
            config['learning_rate'] = lr
            config['name'] = f'lr_{lr}'
            configs.append(config)
        
        # Dropout analysis
        for dropout in self.dropout_rates:
            config = base_config.copy()
            config['dropout_rate'] = dropout
            config['name'] = f'dropout_{dropout}'
            configs.append(config)
        
        # Architecture analysis
        for arch in self.architectures:
            config = base_config.copy()
            config['architecture'] = arch
            config['name'] = f'arch_{arch}'
            configs.append(config)
        
        return configs

# Example usage and testing
if __name__ == "__main__":
    # Test model building
    builder = CNNModelBuilder()
    
    # Build different architectures
    models = {}
    architectures = ['basic', 'advanced', 'resnet', 'attention']
    
    for arch in architectures:
        print(f"Building {arch} model...")
        model = builder.get_model(arch)
        model = builder.compile_model(model)
        models[arch] = model
        
        print(f"{arch.capitalize()} model summary:")
        print(f"Total parameters: {model.count_params():,}")
        print("-" * 50)
    
    # Test hyperparameter configuration
    hp_config = HyperparameterConfig()
    configs = hp_config.get_systematic_configs()
    
    print(f"Generated {len(configs)} systematic configurations")
    for i, config in enumerate(configs[:5]):  # Show first 5
        print(f"Config {i+1}: {config}")
    
    print("Model building and configuration testing completed!")
