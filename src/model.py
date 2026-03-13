import torch
import torch.nn as nn
import torch.nn.functional as F
from ram_utils import RAM_DIM


class PokemonRedCNN(nn.Module):
    def __init__(self):
        super(PokemonRedCNN, self).__init__()
        self.name = "PokemonRedCNN"

        # vision head
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, stride=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2)
        # conv1: 160x144 -> 78x70, conv2: 78x70 -> 37x33, conv3: 37x33 -> 18x16

        self.vision_fc = nn.Linear(64 * 18 * 16, 128)
        self.vision_dropout = nn.Dropout(0.3)

        # context head 
        self.context_fc1 = nn.Linear(RAM_DIM, 64)
        self.context_dropout = nn.Dropout(0.3)
        self.context_fc2 = nn.Linear(64, 64)

        # fusion head
        self.fusion_fc1 = nn.Linear(128 + 64, 64)
        self.fusion_dropout = nn.Dropout(0.3)
        self.fusion_fc2 = nn.Linear(64, 8)

    def forward(self, x, ram):

        # vision head
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.vision_fc(x))
        x = self.vision_dropout(x)

        # context head
        ram = F.relu(self.context_fc1(ram))
        ram = self.context_dropout(ram)
        ram = F.relu(self.context_fc2(ram))

        # fusion head
        fused = torch.cat([x, ram], dim=1)
        fused = F.relu(self.fusion_fc1(fused))
        fused = self.fusion_dropout(fused)
        return self.fusion_fc2(fused)