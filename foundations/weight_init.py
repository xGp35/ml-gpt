import torch
import torch.nn as nn
import math
from typing import List

class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        ans = torch.randn(fan_out, fan_in) * torch.sqrt(torch.tensor(2/(fan_out+fan_in)))
        return torch.round(ans, decimals=4).tolist()

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        ans = torch.randn(fan_out, fan_in) * torch.sqrt(torch.tensor(2/fan_in))
        return torch.round(ans, decimals=4).tolist()

    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        # Use torch.manual_seed(0) once at the start.
        # Sample all weights in layer order with torch.randn(out_dim, in_dim) * std:
        # first (hidden_dim, input_dim), then (hidden_dim, hidden_dim).
        # Keep weights unrounded; do not call the init helpers, which reset the seed.
        # Then sample x = torch.randn(1, input_dim) without resetting the seed.
        # Apply x = torch.relu(x @ W.T) at every layer, with no biases.
        # Return the std of activations after each layer, rounded to 2 decimals.
        # Use round(x.std().item(), 2) with PyTorch's default sample std.
        torch.manual_seed(0)
        if num_layers < 1: return ["Fuck You"]
    
        weight_L = []
        ans = []

        if init_type == 'xavier':
            # add the first layer as its different from the other layers
            std = (2**0.5) * ((input_dim + hidden_dim) ** -0.5)
            weight_L.append(torch.randn(hidden_dim, input_dim) * std)
            # change the std for the other layers
            std = hidden_dim ** -0.5
        elif init_type == 'kaiming':
            std = (2**0.5) * (input_dim ** -0.5)
            weight_L.append(torch.randn(hidden_dim, input_dim) * std)
            # change the std for the other layers
            std = (2**0.5) * (hidden_dim ** -0.5) 
        elif init_type == 'random':
            std = 1.0
            weight_L.append(torch.randn(hidden_dim, input_dim) * std)
        
        for i in range(num_layers-1):
            weight_L.append(torch.randn(hidden_dim, hidden_dim) * std)

        x = torch.randn(1, input_dim)

        for W in weight_L:
            x = torch.relu(x @ W.T)
            ans.append(round(x.std().item(), 2))
        
        return ans
