import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Load and prepare image - USE YOUR OWN IMAGE PATH HERE
img = plt.imread('Cameraman.png')  # Replace with your image path

# Convert to grayscale if image is colored
if len(img.shape) == 3:
    img = np.dot(img[...,:3], [0.299, 0.587, 0.114])

# Perform 3-level wavelet decomposition using convolution
def wavelet_decompose(image, levels=3):
    coeffs = []
    current = image.copy()
    
    for level in range(levels):
        # Downsample
        h, w = current.shape
        
        # Approximate (low-pass): average pooling
        approx = current[::2, ::2]
        
        # Horizontal detail (high-pass in horizontal direction)
        h_detail = current[::2, 1::2] - current[::2, ::2]
        
        # Vertical detail (high-pass in vertical direction)
        v_detail = current[1::2, ::2] - current[::2, ::2]
        
        # Diagonal detail
        d_detail = current[1::2, 1::2] - current[::2, ::2]
        
        coeffs.append((h_detail, v_detail, d_detail))
        current = approx
    
    coeffs.append(current)  # Final approximation
    return coeffs[::-1]  # Reverse to get [approx, L3, L2, L1]

# Perform decomposition
coeffs = wavelet_decompose(img, levels=3)

# Extract coefficients
cA3 = coeffs[0]  # Approximation at level 3
details_L3 = coeffs[1]  # Level 3 details (H, V, D)
details_L2 = coeffs[2]  # Level 2 details
details_L1 = coeffs[3]  # Level 1 details

# Calculate energy for each level
def compute_energy(coeff):
    if isinstance(coeff, tuple):
        return sum(np.sum(np.square(c)) for c in coeff)
    return np.sum(np.square(coeff))

# Energy calculations
energy_approx = compute_energy(cA3)
energy_L3 = compute_energy(details_L3)
energy_L2 = compute_energy(details_L2)
energy_L1 = compute_energy(details_L1)

energies = [energy_approx, energy_L3, energy_L2, energy_L1]
labels = ['Approximation\n(Level 3)', 'Detail\n(Level 3)', 
          'Detail\n(Level 2)', 'Detail\n(Level 1)']

# Plotting
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Original image
axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original Image', fontsize=14, weight='bold')
axes[0].axis('off')

# Energy distribution bar chart
colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']
bars = axes[1].bar(labels, energies, color=colors, edgecolor='black', linewidth=1.5)
axes[1].set_ylabel('Energy', fontsize=12, weight='bold')
axes[1].set_title('Energy Distribution Across Wavelet Levels', fontsize=14, weight='bold')
axes[1].grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.0f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.show()

# Print numerical results
print("WAVELET DECOMPOSITION ENERGY ANALYSIS")
for label, energy in zip(labels, energies):
    print(f"{label.replace(chr(10), ' ')}: {energy:.2f}")
total = sum(energies)
print(f"Total Energy: {total:.2f}")