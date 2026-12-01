import torch.nn as nn


ARCHITECTURES = {
    "2_hidden": [16, 8],
    "3_hidden": [32, 16, 8],
    "4_hidden": [64, 32, 16, 8],
}


class ConfigurableMLP(nn.Module):
    def __init__(self, hidden_sizes):
        super().__init__()
        layers = []
        input_size = 5
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)
