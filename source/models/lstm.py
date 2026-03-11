import torch
import torch.nn as nn
import torch.nn.functional as F


class TheftDetectionLSTM(nn.Module):

    def __init__(self, input_size=6):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )

        self.fc1 = nn.Linear(64, 32)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):

        # x shape: (batch, channels, timesteps)

        # convert to (batch, timesteps, channels)
        x = x.permute(0, 2, 1)

        lstm_out, _ = self.lstm(x)

        # last timestep output
        x = lstm_out[:, -1, :]

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.fc2(x)

        return x