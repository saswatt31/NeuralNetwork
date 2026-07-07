import numpy as np

num_samples = 1000
num_features = 10

np.random.seed(42)
x = np.random.rand(num_samples, num_features) * 100
y = np.sum(x**2, axis=1, keepdims=True) * 0.5 + np.sum(x, axis=1, keepdims=True) * 2.0 + 100

y_min, y_max = np.min(y), np.max(y)
x_min, x_max = np.min(x, axis=0), np.max(x, axis=0)

x = (x - x_min) / (x_max - x_min)
y = (y - y_min) / (y_max - y_min)

epochs = 5000
learning_rate = 0.1

def leaky_RELU(x):
    return np.where(x > 0, x, 0.01 * x)

weights_list = []
weights_list.append(0.1 * np.random.randn(num_features, 16))
for i in range(2):
    weights_list.append(0.1 * np.random.randn(16, 16))
weights_list.append(0.1 * np.random.randn(16, 1))

bias_list = []
for i in range(3):
    bias_list.append(np.zeros(16))
bias_list.append(np.zeros(1))

for i in range(epochs):
    layer_inputs = []
    current_input = x
    layer_inputs.append(current_input)
    z_values = []
    
    for index, (w, b) in enumerate(zip(weights_list, bias_list)):
        z = np.dot(current_input, w) + b
        z_values.append(z)
        if index == len(weights_list) - 1:
            current_input = z
        else:
            current_input = leaky_RELU(z)
        layer_inputs.append(current_input)
        
    output = current_input
    MSE = np.mean((output - y)**2)
    
    if i % 100 == 0:
        print(f"Epoch {i+1}/{epochs}, MSE: {MSE:.6f}")
        
    if MSE < 0.000001:
        break
        
    error_derivative = (2 / num_samples) * (output - y)
    
    gradients_w = [None] * len(weights_list)
    gradients_b = [None] * len(bias_list)
    
    delta = error_derivative
    gradients_w[-1] = np.dot(layer_inputs[-2].T, delta)
    gradients_b[-1] = np.sum(delta, axis=0)
    
    for j in range(len(weights_list) - 2, -1, -1):
        delta = np.dot(delta, weights_list[j+1].T)
        delta = delta * np.where(z_values[j] > 0, 1, 0.01)
        gradients_w[j] = np.dot(layer_inputs[j].T, delta)
        gradients_b[j] = np.sum(delta, axis=0)
        
    for j in range(len(weights_list)):
        weights_list[j] = weights_list[j] - learning_rate * gradients_w[j]
        bias_list[j] = bias_list[j] - learning_rate * gradients_b[j]

print(f"\nTraining finished. Final MSE: {MSE:.6f}")

np.savez(
    'my_data.npz',
    weights=np.array(weights_list, dtype=object),
    biases=np.array(bias_list, dtype=object),
    y_min=np.array([y_min]),
    y_max=np.array([y_max]),
    x_min=np.array([x_min]),
    x_max=np.array([x_max])
)

print("Model configurations successfully saved to 'my_data.npz'.")