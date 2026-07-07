import numpy as np

def leaky_RELU(x):
    return np.where(x > 0, x, 0.01 * x)

num_features = 10
np.random.seed(100)
x = np.random.rand(5, num_features) * 100

def predict(input_data):
    with np.load('my_data.npz', allow_pickle=True) as data:
        weights_list = list(data['weights'])
        bias_list = list(data['biases'])
        y_min = data['y_min'][0]
        y_max = data['y_max'][0]
        x_min = data['x_min'][0]
        x_max = data['x_max'][0]
        
        input_data = (input_data - x_min) / (x_max - x_min)
        current_input = input_data
        
        for index, (w, b) in enumerate(zip(weights_list, bias_list)):
            z = np.dot(current_input, w) + b
            if index == len(weights_list) - 1:
                current_input = z
            else:
                current_input = leaky_RELU(z)
                
        output = current_input * (y_max - y_min) + y_min
        print(f"Predicted values:\n{output}")
        return output

predicted_output = predict(x)
