import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        # X: (n_samples, n_features)
        # y: (n_samples,) targets
        # epochs: number of training iterations
        # lr: learning rate
        #
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        # Initialize w = zeros, b = 0
        # return (np.round(w, 5), round(b, 5))
        
        # w = np.random.randn((X.shape[1], 1)) * np.sqrt(2/X.shape[1])
        w = np.zeros(X.shape[1])
        b = 0

        for i in range(epochs):

            # forward pass
            y_hat = X @ w + b
            diff = y_hat - y

            # calculate loss
            loss = np.mean((diff)**2)

            # backward pass ( loss.backward() )
            dw = 2 * np.mean(X.T * diff, axis = 1).squeeze()
            db = 2 * np.mean(diff)

            # parameter update
            w = w - lr * dw
            b = b - lr * db
        
        return (np.round(w, 5), np.round(b, 5))
        
