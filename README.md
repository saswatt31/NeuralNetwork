# Housing Price Predictor Built From Scratch

This project is the culmination of my journey into understanding machine learning on a fundamental level. I decided to build a deep neural network entirely from scratch without relying on any external AI frameworks like TensorFlow or PyTorch. The goal was to solve a complex problem predicting housing prices based on a multitude of synthetic features.

![Neural Network Architecture](https://upload.wikimedia.org/wikipedia/commons/e/e4/Artificial_neural_network.svg)

## My Experience Building This

When I first started this project, I was honestly intimidated by the mathematics behind neural networks. Writing code that simply calls an API is one thing, but manually calculating gradients and propagating errors back through multiple layers felt like an enormous undertaking. 

Learning about gradient descent was the turning point for me. The concept of finding the lowest point of a loss function by taking steps in the opposite direction of the gradient blew my mind. It was no longer just magic. It was a tangible mathematical process that I could code and optimize. I spent days staring at the chain rule, trying to wrap my head around how each weight and bias contributed to the final error. 

The hardest part by far was dealing with the multi hidden layer matrix configurations. In a single layer network, the math is relatively straightforward, but as soon as I added more hidden layers, the matrix multiplications became incredibly complex. Aligning the dimensions of the weights, biases, and activations across several layers was a massive struggle. I hit countless dimension mismatch errors. It was incredibly frustrating to see the training process fail or produce exploding gradients because I had slightly misaligned a transpose operation. I had to manually trace the shape of every matrix at each step of the forward and backward propagation phases.

Configuring this completely without any AI assistance forced me to deeply understand what every line of code was doing. There was no auto completion for the math, and no simple debugging tool that would tell me my derivative was slightly off. I learned the hard way how important the learning rate is, and why functions like Leaky ReLU are so crucial for preventing neurons from dying out during training.

It took a lot of patience, but when the model finally started converging and the Mean Squared Error dropped to an acceptable level, the feeling of accomplishment was unmatched. Building this has given me a profound appreciation for modern machine learning frameworks and the incredible complexity they abstract away from us.

## Files

1. `neuron.py`: A simpler, single hidden layer neural network implementation used to grasp the basic concepts of forward and backward propagation.
2. `NeuralNetwork.py`: The core of this project, featuring a multi hidden layer architecture capable of learning non linear patterns from the housing price dataset.
3. `NeuralNetworkPredict.py`: A script that loads the trained model configurations from `my_data.npz` and makes predictions on new data.
