import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)
        x = np.array(x)     # [1,30]
        x = np.expand_dims(x, axis=0)
        #print(x.shape)
        W1 = np.array(W1)   # [200, 30], W1.T is [30, 200]
        b1 = np.array(b1)   # [200,] b1 is broadcasted automatically to [1, 200]
        W2 = np.array(W2)   # [27, 200], W2.T is [200, 27]
        b2 = np.array(b2)   # [27,] b2 is broadcasted automatically to is [1, 27]
        y_true = np.array(y_true)   #[27,] broadcasted to [1,27]
        n = len(y_true) # This is the vocab_size

        # forward pass
        hpreact = x @ W1.T + b1     # [1, 200]
        h = np.maximum(hpreact, 0)  # [1, 200]
        logits = h @ W2.T + b2      # [1, 27]
        loss = ((logits - y_true)**2).mean(keepdims=True) #[1]
        #print(logits.shape)
        # backward pass
        dlogits = np.zeros_like(logits)
        dlogits = 2/n*(logits-y_true)   # [1, 27]
        dh = dlogits @ W2               # [1, 200]
        #print(dlogits.T.shape, "---" ,h.shape)
        dW2 = dlogits.T @ h             # [27, 200]
        db2 = dlogits.sum(axis=0)       # no sum over examples required here, as we are dealing with only one example

        dhpreact = (hpreact > 0).astype(float)*dh   # [1, 200] also can be h.float()*dh
        dx = dhpreact @ W1              # [1, 30]
        dW1 = dhpreact.T @ x            # [200, 30] 
        db1 = dhpreact.sum(axis=0)      # no sum over examples required here, as we are dealing with only one example

        ans = {
            'loss': np.round(np.squeeze(loss), 4),
            'dW1': np.round(dW1, 4),
            'db1': np.round(db1, 4),
            'dW2': np.round(dW2, 4),
            'db2': np.round(db2, 4),
        }

        return ans

