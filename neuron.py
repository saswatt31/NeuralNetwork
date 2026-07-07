import numpy as np

num_samples = 1000
num_features = 10

np.random.seed(42)
x = np.random.rand(num_samples, num_features) * 100
y = np.sum(x**2, axis=1, keepdims=True) * 0.5 + np.sum(x, axis=1, keepdims=True) * 2.0 + 100

x = (x - np.min(x, axis=0)) / (np.max(x, axis=0) - np.min(x, axis=0))
y = (y - np.min(y)) / (np.max(y) - np.min(y))

weights = np.random.rand(num_features, 16)
weights2 = np.random.rand(16, 1)
bias = np.random.rand(16)
bias2 = np.random.rand(1)
epochs = 5000

def leaky_RELU(x):
    return np.where(x > 0, x, 0.01 * x)

for i in range(epochs):
    z = np.dot(x, weights) + bias
    output = leaky_RELU(z)
    output2 = np.dot(output, weights2) + bias2
    MSE = 0.5 * np.mean((output2 - y)**2)
    
    if i % 100 == 0:
        print(f"Epoch {i+1}/{epochs}, MSE: {MSE:.4f}")
        
    if MSE < 0.001:
        break
        
    error_derivative = output2 - y
    delta_hidden = np.dot(error_derivative, weights2.T) * np.where(z > 0, 1, 0.01)
    
    gradient_weights = np.dot(x.T, delta_hidden) / num_samples
    gradient_weights2 = np.dot(output.T, error_derivative) / num_samples
    gradient_bias = np.sum(delta_hidden, axis=0) / num_samples
    gradient_bias2 = np.sum(error_derivative, axis=0) / num_samples
    
    weights = weights - 0.1 * gradient_weights
    weights2 = weights2 - 0.1 * gradient_weights2
    bias = bias - 0.1 * gradient_bias
    bias2 = bias2 - 0.1 * gradient_bias2

print(f"Training finished. Final MSE: {MSE:.4f}")
