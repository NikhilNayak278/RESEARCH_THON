"""
1_load_and_explore.py
Load and explore the space shield dataset
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def load_data(filepath):
    """Load CSV dataset"""
    df = pd.read_csv(filepath)
    return df

def explore_data(df):
    """Basic data exploration"""
    print("=" * 80)
    print("DATASET EXPLORATION")
    print("=" * 80)
    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumn names:\n{df.columns.tolist()}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nBasic Statistics:\n{df.describe()}")

    print(f"\nUnique Platforms: {df['Used_in'].unique()}")
    print(f"\nUnique Radiations: {df['Radiation_Attenuated'].unique()}")
    print(f"\nWeight Range: {df['Total_Weight_kg'].min()} - {df['Total_Weight_kg'].max()} kg")
    print(f"Attenuation Range: {df['Attenuation_%'].min()} - {df['Attenuation_%'].max()}%")

def visualize_data(df):
    """Create visualization plots"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Weight distribution
    axes[0, 0].hist(df['Total_Weight_kg'], bins=20, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Shield Weight Distribution')
    axes[0, 0].set_xlabel('Weight (kg)')
    axes[0, 0].set_ylabel('Frequency')

    # Plot 2: Attenuation distribution
    axes[0, 1].hist(df['Attenuation_%'], bins=20, color='lightgreen', edgecolor='black')
    axes[0, 1].set_title('Attenuation % Distribution')
    axes[0, 1].set_xlabel('Attenuation %')
    axes[0, 1].set_ylabel('Frequency')

    # Plot 3: Weight vs Attenuation
    axes[1, 0].scatter(df['Total_Weight_kg'], df['Attenuation_%'], alpha=0.6, color='orange')
    axes[1, 0].set_title('Weight vs Attenuation %')
    axes[1, 0].set_xlabel('Weight (kg)')
    axes[1, 0].set_ylabel('Attenuation %')
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Platform count
    platform_counts = df['Used_in'].value_counts()
    axes[1, 1].bar(range(len(platform_counts)), platform_counts.values, color='coral')
    axes[1, 1].set_xticks(range(len(platform_counts)))
    axes[1, 1].set_xticklabels(platform_counts.index, rotation=45, ha='right')
    axes[1, 1].set_title('Platforms Distribution')
    axes[1, 1].set_ylabel('Count')

    plt.tight_layout()
    plt.savefig('01_data_exploration.png', dpi=300)
    print("\n✅ Visualization saved as '01_data_exploration.png'")
    plt.show()

if __name__ == "__main__":
    # Load data
    df = load_data('sample_space_shields.csv')

    # Explore
    explore_data(df)

    # Visualize
    visualize_data(df)