

"""
4_genetic_algorithm_optimization.py
Use genetic algorithm to optimize shield designs
Uses DEAP library
"""

import numpy as np
import pickle
from deap import base, creator, tools, algorithms
from tensorflow import keras
import random

# Load preprocessed data
with open('preprocessed_data.pkl', 'rb') as f:
    data_pkg = pickle.load(f)

scaler = data_pkg['scaler']
material_names = data_pkg['material_names']
radiation_mapping = data_pkg['radiation_mapping']

# Load trained model
model = keras.models.load_model('neural_network_model.h5', compile=False)


# --- Setup DEAP ---
creator.create("FitnessMax", base.Fitness, weights=(1.0,))  # Maximize attenuation
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

def create_individual():
    """Create random shield design"""
    # Individual: [mat1_weight, mat2_weight, ..., mat8_weight, radiation_type]
    individual = []
    for _ in range(len(material_names)):
        individual.append(random.uniform(0, 50))  # Random weight 0-50kg
    individual.append(random.randint(0, len(radiation_mapping) - 1))  # Random radiation type
    return creator.Individual(individual)

def evaluate_shield(individual):
    """Evaluate shield using trained neural network"""
    # Normalize the individual using the scaler
    individual_array = np.array(individual).reshape(1, -1)
    individual_normalized = scaler.transform(individual_array)

    # Predict attenuation
    attenuation = model.predict(individual_normalized, verbose=0)[0][0]

    # Fitness: Higher attenuation is better, but also penalize high weight
    total_weight = sum(individual[:-1])
    fitness = attenuation - (total_weight * 0.1)  # Penalize weight

    return (fitness,)

def mutate_shield(individual, mu=0, sigma=5):
    """Mutation: randomly change material weights"""
    for i in range(len(material_names)):
        if random.random() < 0.3:  # 30% chance to mutate each material
            individual[i] += random.gauss(mu, sigma)
            individual[i] = max(0, min(50, individual[i]))  # Keep in [0, 50] range
    return (individual,)

def crossover_shields(ind1, ind2):
    """Crossover: blend two shield designs"""
    # Simple one-point crossover
    cxpoint = random.randint(1, len(ind1) - 1)
    ind1[cxpoint:], ind2[cxpoint:] = ind2[cxpoint:], ind1[cxpoint:]
    return ind1, ind2

# Register genetic operators
toolbox.register("individual", create_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", evaluate_shield)
toolbox.register("mate", crossover_shields)
toolbox.register("mutate", mutate_shield)
toolbox.register("select", tools.selNSGA2)

def run_genetic_algorithm(pop_size=50, generations=50):
    """Run genetic algorithm"""
    print("=" * 80)
    print("GENETIC ALGORITHM OPTIMIZATION")
    print("=" * 80)

    # Create population
    pop = toolbox.population(n=pop_size)
    print(f"\n✅ Created population of {pop_size} shield designs")

    # Run algorithm
    print(f"📊 Running {generations} generations...")
    pop, logbook = algorithms.eaSimple(
        pop, toolbox,
        cxpb=0.7,  # Crossover probability
        mutpb=0.3,  # Mutation probability
        ngen=generations,
        verbose=1
    )

    # Get best individual
    best_ind = tools.selBest(pop, k=1)[0]
    best_fitness = best_ind.fitness.values[0]

    print(f"\n" + "=" * 80)
    print("OPTIMIZATION RESULTS")
    print("=" * 80)
    print(f"\nBest Shield Design Found:")
    print(f"  Fitness Score: {best_fitness:.4f}")

    # Extract materials and weights
    print(f"\n  Material Composition:")
    total_weight = 0
    for i, material in enumerate(material_names):
        weight = best_ind[i]
        if weight > 0.1:  # Only show materials with significant weight
            print(f"    {material}: {weight:.2f} kg")
            total_weight += weight

    print(f"\n  Total Weight: {total_weight:.2f} kg")

    # Predict actual attenuation for best design
    best_normalized = scaler.transform(np.array(best_ind).reshape(1, -1))
    predicted_attenuation = model.predict(best_normalized, verbose=0)[0][0]
    print(f"  Predicted Attenuation: {predicted_attenuation:.2f}%")

    # Save results
    results = {
        'best_individual': best_ind,
        'best_fitness': best_fitness,
        'predicted_attenuation': predicted_attenuation,
        'total_weight': total_weight,
        'population': pop,
        'logbook': logbook
    }

    with open('optimization_results.pkl', 'wb') as f:
        pickle.dump(results, f)

    print(f"\n✅ Saved optimization results to 'optimization_results.pkl'")

    return best_ind, results

if __name__ == "__main__":
    # Run genetic algorithm
    best_shield, results = run_genetic_algorithm(pop_size=50, generations=50)

    print("\n" + "=" * 80)
    print("✅ GENETIC ALGORITHM COMPLETE!")
    print("=" * 80)