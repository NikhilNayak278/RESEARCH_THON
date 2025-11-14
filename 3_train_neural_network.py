"""
3_train_neural_network.py
Train a neural network to predict attenuation % from shield composition
Uses TensorFlow/Keras
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from tensorflow.keras import losses, metrics

def build_model(input_shape):
    """Build neural network model"""
    model = models.Sequential([
        layers.Input(shape=(input_shape,)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)  # Output: attenuation %
    ])



    model.compile(
        optimizer='adam',
        loss=losses.MeanSquaredError(),
        metrics=[metrics.MeanAbsoluteError()]
    )

    return model

def train_model(X_train, y_train, X_test, y_test):
    """Train the neural network"""
    print("=" * 80)
    print("NEURAL NETWORK TRAINING")
    print("=" * 80)

    # Build model
    model = build_model(X_train.shape[1])
    print(f"\n✅ Model created")
    print(f"   Input shape: {X_train.shape[1]} features")
    print(f"   Output: 1 value (Attenuation %)")

    # Train
    print(f"\n📊 Training on {len(X_train)} samples...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=8,
        verbose=1,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)
        ]
    )

    # Evaluate
    y_pred_train = model.predict(X_train, verbose=0).flatten()
    y_pred_test = model.predict(X_test, verbose=0).flatten()

    train_mse = mean_squared_error(y_train, y_pred_train)
    test_mse = mean_squared_error(y_test, y_pred_test)
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)

    print(f"\n" + "=" * 80)
    print("TRAINING RESULTS")
    print("=" * 80)
    print(f"\nTraining Set:")
    print(f"  MSE: {train_mse:.4f}")
    print(f"  MAE: {train_mae:.4f}")
    print(f"  R² Score: {train_r2:.4f}")

    print(f"\nTest Set:")
    print(f"  MSE: {test_mse:.4f}")
    print(f"  MAE: {test_mae:.4f}")
    print(f"  R² Score: {test_r2:.4f}")

    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history['loss'], label='Training Loss')
    axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_test, y_pred_test, alpha=0.6)
    axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[1].set_title(f'Predictions vs Actual (Test Set, R²={test_r2:.4f})')
    axes[1].set_xlabel('Actual Attenuation %')
    axes[1].set_ylabel('Predicted Attenuation %')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('02_training_results.png', dpi=300)
    print(f"\n✅ Saved training plot to '02_training_results.png'")

    # Save model
    model.save('neural_network_model.h5')
    print(f"✅ Saved model to 'neural_network_model.h5'")

    return model, history

def load_preprocessed_data():
    """Load preprocessed data"""
    with open('preprocessed_data.pkl', 'rb') as f:
        data_pkg = pickle.load(f)
    return data_pkg

if __name__ == "__main__":
    # Load preprocessed data
    print("Loading preprocessed data...")
    data_pkg = load_preprocessed_data()

    # Train model
    model, history = train_model(
        data_pkg['X_train'],
        data_pkg['y_train'],
        data_pkg['X_test'],
        data_pkg['y_test']
    )

    print("\n" + "=" * 80)
    print("✅ TRAINING COMPLETE!")
    print("=" * 80)