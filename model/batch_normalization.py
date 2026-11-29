import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        # x -> [32, 64]
        # gamma -> [1, 64]
        # beta -> [1, 64]
        # running_mean -> [1, 64]
        # running_var -> [1,64]
        # momentum = 0.001 -> scalar
        # eps = 1e-5 -> scalar
        # training = boolean
        hprebn = np.array(x)  # [32, 64]
        gamma = np.array(gamma)
        beta = np.array(beta)
        running_mean = np.array(running_mean)
        running_var = np.array(running_var)

        if training == True:
            bnmean = hprebn.mean(axis = 0, keepdims=True)    # [1, 64]
            bnvar = hprebn.var(axis = 0, keepdims=True)      # [1, 64]
            bnvar_inv = 1 / np.sqrt(bnvar + eps)            # [1, 64]

            running_mean = (1-momentum)*running_mean + momentum*bnmean
            running_var = (1-momentum)*running_var + momentum*bnvar
            
            bnraw = (hprebn - bnmean) * bnvar_inv
            hpreact = gamma * bnraw + beta
        if training == False:
            hprebn = x  # [1, 64]
            bnraw = (hprebn - running_mean) * 1 / np.sqrt(running_var + eps)
            hpreact = gamma * bnraw + beta
        
        running_mean = np.round(np.squeeze(running_mean), 4)
        running_var = np.round(np.squeeze(running_var), 4)
        return (np.round(hpreact, 4), running_mean, running_var)

