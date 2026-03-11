import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()

        # BiLSTM output = hidden_dim * 2
        self.attention = nn.Linear(hidden_dim * 2, 1)

    def forward(self, lstm_output):

        # lstm_output: (batch, seq_len, hidden*2)

        weights = torch.softmax(self.attention(lstm_output), dim=1)

        context = torch.sum(weights * lstm_output, dim=1)

        return context


class CNN_BiLSTM_Attention(nn.Module):

    def __init__(self):

        super().__init__()

        # ------------------
        # CNN Feature Extractor
        # ------------------

        self.conv1 = nn.Conv1d(1034, 128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.MaxPool1d(2)

        # ------------------
        # BiLSTM
        # ------------------

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )
        self.dropout = nn.Dropout(0.3)

        # ------------------
        # Attention
        # ------------------

        self.attention = Attention(256)

        self.dropout = nn.Dropout(0.3)

        # ------------------
        # Classifier
        # ------------------

        self.fc1 = nn.Linear(512, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):

        # x shape: (batch, 6, 1034)

        # ------------------
        # CNN
        # ------------------

        x = x.permute(0, 2, 1)  # (batch, 1034, 6)

        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # ------------------
        # Prepare for LSTM
        # ------------------

        x = x.permute(0, 2, 1)  # (batch, seq_len, features)

        # ------------------
        # BiLSTM
        # ------------------

        lstm_out, _ = self.lstm(x)

        lstm_out = self.dropout(lstm_out)

        # ------------------
        # Attention
        # ------------------

        context = self.attention(lstm_out)

        context = self.dropout(context)

        # ------------------
        # Classifier
        # ------------------

        x = torch.relu(self.fc1(context))

        x = self.fc2(x)

        return x