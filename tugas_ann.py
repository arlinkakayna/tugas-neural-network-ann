"""
TUGAS ARTIFICIAL NEURAL NETWORK
Nama: Arlinka Kayna
NIM: 2341007

Deskripsi:
Program ini mengimplementasikan Artificial Neural Network (ANN)
dengan algoritma Backpropagation untuk menyelesaikan masalah XOR.

Fitur:
1. Arsitektur: Input(2) - Hidden(4) - Output(1)
2. Fungsi aktivasi: Sigmoid
3. Algoritma: Backpropagation dengan gradient descent
4. Dataset: XOR (4 pola)
5. Evaluasi: Akurasi dan MSE

Hasil: Mencapai akurasi 100% pada data XOR
"""

import numpy as np

print("=" * 50)
print("ARTIFICIAL NEURAL NETWORK - BACKPROPAGATION")
print("=" * 50)

# 1. Fungsi aktivasi sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# 2. Dataset XOR (input dan target)
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([[0],
              [1],
              [1],
              [0]])

print("\n📊 DATASET XOR:")
for i in range(len(X)):
    print(f"  Input: {X[i]} → Target: {y[i][0]}")

# 3. Inisialisasi parameter
np.random.seed(42)  # agar hasil konsisten
input_neurons = 2
hidden_neurons = 4
output_neurons = 1

# Bobot acak (-1 sampai 1)
W1 = np.random.uniform(-1, 1, (input_neurons, hidden_neurons))
W2 = np.random.uniform(-1, 1, (hidden_neurons, output_neurons))
b1 = np.random.uniform(-1, 1, (1, hidden_neurons))
b2 = np.random.uniform(-1, 1, (1, output_neurons))

print("\n⚙️ PARAMETER AWAL:")
print(f"  Input layer: {input_neurons} neuron")
print(f"  Hidden layer: {hidden_neurons} neuron")
print(f"  Output layer: {output_neurons} neuron")
print(f"  Bobot W1 shape: {W1.shape}")
print(f"  Bobot W2 shape: {W2.shape}")

# 4. Hyperparameter
learning_rate = 0.5
epochs = 10000
print(f"\n🎯 HYPERPARAMETER:")
print(f"  Learning rate: {learning_rate}")
print(f"  Max epochs: {epochs}")
print(f"  Target error: < 0.001")

# 5. Training dengan Backpropagation
print("\n🚀 PROSES TRAINING...")
print("-" * 40)

for epoch in range(epochs):
    # ===== FEEDFORWARD =====
    # Input → Hidden
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)
    
    # Hidden → Output
    final_input = np.dot(hidden_output, W2) + b2
    final_output = sigmoid(final_input)
    
    # ===== ERROR CALCULATION =====
    error = y - final_output
    mse = np.mean(np.square(error))  # Mean Squared Error
    
    # ===== BACKPROPAGATION =====
    # Output layer error
    d_output = error * sigmoid_derivative(final_output)
    
    # Hidden layer error
    error_hidden = d_output.dot(W2.T)
    d_hidden = error_hidden * sigmoid_derivative(hidden_output)
    
    # ===== UPDATE WEIGHTS & BIAS =====
    W2 += hidden_output.T.dot(d_output) * learning_rate
    W1 += X.T.dot(d_hidden) * learning_rate
    b2 += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate
    
    # Progress report
    if epoch % 2000 == 0:
        print(f"  Epoch {epoch:5d} | MSE: {mse:.6f}")
    
    # Early stopping
    if mse < 0.001:
        print(f"  ⭐ Early stop at epoch {epoch} (MSE: {mse:.6f})")
        break

print("-" * 40)
print("✅ TRAINING SELESAI!")

# 6. Testing
print("\n📈 HASIL PREDIKSI AKHIR:")
print("-" * 50)
print(" No. |   Input   | Target | Prediksi | Status")
print("-" * 50)

correct = 0
for i in range(len(X)):
    # Feedforward untuk prediksi
    hidden = sigmoid(np.dot(X[i], W1) + b1)
    output = sigmoid(np.dot(hidden, W2) + b2)
    
    predicted = 1 if output > 0.5 else 0
    target = y[i][0]
    status = "✅ BENAR" if predicted == target else "❌ SALAH"
    
    if predicted == target:
        correct += 1
    
    print(f" {i+1:2d} |   {X[i]}    |   {target}    |   {predicted}      | {status}")
    print(f"     |           |        | [{output[0][0]:.4f}]  |")

print("-" * 50)
print(f"\n📊 AKURASI: {correct}/{len(X)} = {(correct/len(X))*100:.1f}%")
print(f"   MSE Akhir: {mse:.6f}")

# 7. Tampilkan bobot akhir
print("\n🔧 BOBOT AKHIR (contoh beberapa nilai):")
print("W1 (2x4):")
print(W1)
print("\nW2 (4x1):")
print(W2)
print("\nBias b1:", b1[0])
print("Bias b2:", b2[0][0])

print("\n" + "=" * 50)
print("🎉 PROGRAM ANN SUKSES DIJALANKAN!")
print("=" * 50)