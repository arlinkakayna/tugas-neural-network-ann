# ANN SUPER SIMPLE - JANGAN PAKE NUMPY DULU
print("ANN SEDERHANA - XOR PROBLEM")
print("="*30)

# Data
inputs = [[0,0], [0,1], [1,0], [1,1]]
targets = [0, 1, 1, 0]

# Bobot manual
w1 = 0.7
w2 = -0.5
bias = 0.1

print("\nBobot awal:")
print(f"w1 = {w1}, w2 = {w2}, bias = {bias}")

print("\nPerhitungan:")
for i in range(len(inputs)):
    x1 = inputs[i][0]
    x2 = inputs[i][1]
    target = targets[i]
    
    # Hitung output
    net = (x1 * w1) + (x2 * w2) + bias
    output = 1 if net > 0.5 else 0
    
    print(f"Input [{x1},{x2}] -> Net={net:.2f} -> Output={output} (Target={target})")

print("\n=== SELESAI ===")
input("Tekan Enter untuk keluar...")