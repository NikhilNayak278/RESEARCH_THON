"""
2_preprocessing.py
Preprocess data and prepare features for neural network
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle

def extract_materials_and_weights(composition_str):
    """
    Extract individual materials and weights from composition string
    Example: "Aluminum (15.99kg); Tantalum (34.28kg)"
    -> Returns: [("Aluminum", 15.99), ("Tantalum", 34.28)]
    """
    materials_list = []
    components = composition_str.split(';')

    for comp in components:
        comp = comp.strip()
        if '(' in comp and 'kg)' in comp:
            # Extract material name and weight
            material = comp.split('(')[0].strip()
            weight_str = comp.split('(')[1].replace('kg)', '').strip()
            try:
                weight = float(weight_str)
                materials_list.append((material, weight))
            except:
                pass

    return materials_list

def get_all_materials():
    """Return list of all possible materials"""
    return [
        "Hydrogen (in polyethylene, water)",
        "Carbon (in polyethylene, Kevlar)",
        "Boron (in BNNTs)",
        "Nitrogen (in Kevlar, BNNTs)",
        "Aluminum",
        "Tantalum",
        "Tungsten",
        "Lead"
    ]

def create_material_vectors(df):
    """
    Convert material composition to numerical features
    For each material, calculate its weight in the shield
    """
    all_materials = get_all_materials()
    material_weights = []

    for idx, row in df.iterrows():
        composition = row['Shield_Composition']
        materials_list = extract_materials_and_weights(composition)

        # Create vector: [weight_of_mat1, weight_of_mat2, ..., weight_of_mat8]
        vector = [0.0] * len(all_materials)
        for material, weight in materials_list:
            if material in all_materials:
                material_idx = all_materials.index(material)
                vector[material_idx] = weight

        material_weights.append(vector)

    return np.array(material_weights), all_materials

def preprocess_data(csv_filepath):
    """Main preprocessing function"""
    print("=" * 80)
    print("DATA PREPROCESSING")
    print("=" * 80)

    # Load data
    df = pd.read_csv(csv_filepath)
    print(f"\n✅ Loaded {len(df)} shield designs")

    # Extract material features
    X_materials, material_names = create_material_vectors(df)
    print(f"✅ Created material weight vectors ({X_materials.shape[1]} materials)")

    # Extract radiation type as category
    radiation_types = df['Radiation_Attenuated'].unique()
    radiation_mapping = {rad: i for i, rad in enumerate(radiation_types)}
    X_radiation = df['Radiation_Attenuated'].map(radiation_mapping).values.reshape(-1, 1)
    print(f"✅ Encoded radiation types: {dict(radiation_mapping)}")

    # Combine all features
    X = np.hstack([X_materials, X_radiation])

    # Target variable: Attenuation %
    y = df['Attenuation_%'].values
    print(f"✅ Target variable (Attenuation %) range: {y.min():.1f}% - {y.max():.1f}%")

    # Normalize features
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X)
    print(f"✅ Features normalized (mean=0, std=1)")

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_normalized, y, test_size=0.2, random_state=42
    )
    print(f"\n✅ Train set: {X_train.shape[0]} samples")
    print(f"✅ Test set: {X_test.shape[0]} samples")

    # Save preprocessed data
    data_package = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'material_names': material_names,
        'radiation_mapping': radiation_mapping,
        'original_df': df
    }

    with open('preprocessed_data.pkl', 'wb') as f:
        pickle.dump(data_package, f)

    print(f"\n✅ Saved preprocessed data to 'preprocessed_data.pkl'")

    return data_package

if __name__ == "__main__":
    data_pkg = preprocess_data('sample_space_shields.csv')
    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETE!")
    print("=" * 80)