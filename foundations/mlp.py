import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        x = np.expand_dims(x, axis=0)
        L = len(biases)
        for i, (W, b) in enumerate(zip(weights, biases)): 
            h = x @ W + b
            if i == L-1:
                x = h
            else:
                x = np.maximum(h, 0)
        return np.round(x.flatten(), 4)
