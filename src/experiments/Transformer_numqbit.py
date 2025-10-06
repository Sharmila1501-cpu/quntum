import time

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import OneHotEncoder
import matplotlib
import matplotlib.pyplot as plt


# Define the autoencoder neural network
class Autoencoder(nn.Module):
    def __init__(self, input_size=25, h1=11, h2=5):
        super(Autoencoder, self).__init__()
        self.h1 = h1
        self.h2 = h2
        self.input_size = input_size
        self.encoder = nn.Sequential(
            nn.Linear(self.input_size, self.h1),
            nn.Linear(self.h1, self.h2),

        )
        self.decoder = nn.Sequential(
            nn.Linear(self.h2, self.h1),
            nn.Linear(self.h1, self.input_size),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class TransformerClassifier(nn.Module):
    def __init__(
            self,
            input_dim: int = 9,  # number of features (treated as sequence length)
            d_model: int = 18,  # hidden dimension (like your "18")
            nhead: int = 3,  # attention heads (d_model must be divisible by nhead)
            num_layers: int = 2,  # number of transformer encoder layers
            dim_feedforward: int = 64,
            dropout: float = 0.1,
            output_dim: int = 2,  # number of classes / output dims
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"

        self.seq_len = input_dim  # treat each feature as a token
        # Project each scalar feature -> d_model vector
        self.token_proj = nn.Linear(1, d_model)

        # Learnable positional embeddings for sequence length = input_dim
        self.pos_emb = nn.Parameter(torch.zeros(1, self.seq_len, d_model))

        # Transformer encoder (uses batch_first=True for convenience)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classifier head
        self.pool_dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_model, output_dim)

        # initialization (optional, helps convergence)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        nn.init.xavier_uniform_(self.token_proj.weight)
        if self.token_proj.bias is not None:
            nn.init.zeros_(self.token_proj.bias)
        nn.init.xavier_uniform_(self.fc_out.weight)
        if self.fc_out.bias is not None:
            nn.init.zeros_(self.fc_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Tensor of shape (batch_size, input_dim)  -- e.g., (B, 4)
        returns: logits of shape (batch_size, output_dim)
        """
        if x.dim() != 2 or x.size(1) != self.seq_len:
            raise ValueError(f"Expected input shape (B, {self.seq_len}), got {tuple(x.shape)}")

        # make tokens: (B, seq_len, 1)
        x_tokens = x.unsqueeze(-1)

        # project tokens to d_model: (B, seq_len, d_model)
        x_proj = self.token_proj(x_tokens)

        # add positional embeddings
        x_proj = x_proj + self.pos_emb  # broadcasting over batch

        # transformer encoder
        encoded = self.encoder(x_proj)  # (B, seq_len, d_model)

        # pooling (mean over tokens). You can replace with [CLS]-style token if wanted
        pooled = encoded.mean(dim=1)  # (B, d_model)
        pooled = self.pool_dropout(pooled)

        logits = self.fc_out(pooled)  # (B, output_dim)
        return logits






if __name__ == '__main__':
    matplotlib.use("tkagg")

    # Params
    test_size = 0.20
    random_state = 42
    numero_di_qubit = 2
    lr_ae = 0.001
    num_epochs_ae = 700
    batch_size_ae = 16
    runs = 5  # Number of runs
    epochs = 300  # Number of epochs
    lr = 0.001

    list_num_qbit = [2,3,4,5,6,7,8,9,10]
    for q in list_num_qbit:
        numero_di_qubit = q

        # Seeds
        np.random.seed(random_state)
        torch.manual_seed(random_state)
        random.seed(random_state)

        # Load and preprocess the data
        data = pd.read_csv("../../data/Cleveland Dataset.csv")
        X = data.drop(columns=["target"]).values
        y = data["target"].values.reshape(-1, 1)

        # Categorical
        X_cat = data[['ca', 'sex', 'fbs', 'restecg', 'cp', 'thal', 'exang', 'slope']]

        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X_cat, y, test_size=test_size, random_state=random_state)
        scalerOHE = OneHotEncoder(sparse_output=False)  # _output
        X_train_std = scalerOHE.fit_transform(X_train)
        X_test_std = scalerOHE.transform(X_test)

        # Initialize the autoencoder and define the loss function and optimizer
        autoencoder = Autoencoder(h2=numero_di_qubit)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(autoencoder.parameters(), lr_ae)

        # Train the model
        for epoch in range(num_epochs_ae):
            loss_tot = 0
            for i in range(0, len(X_train_std), batch_size_ae):
                # Get the batch
                batch_X = torch.FloatTensor(X_train_std[i:i + batch_size_ae])
                optimizer.zero_grad(set_to_none=True)
                # Forward pass
                outputs = autoencoder(batch_X)
                loss = criterion(outputs, batch_X)

                # Backward pass and optimization

                loss.backward()
                optimizer.step()
                loss_tot += loss.item() * (len(batch_X))

            loss_tot = loss_tot / len(X_train_std)
            # # Print the loss every 10 epochs
            # if (epoch + 1) % 100 == 0:
            #     print('Epoch [{}/{}], Loss: {:.4f}'.format(epoch + 1, num_epochs_ae, loss_tot))

        # Create encoded data
        encoded_data = autoencoder.encoder(torch.from_numpy(X_train_std).float()).detach().numpy()
        encoded_data_test = autoencoder.encoder(torch.from_numpy(X_test_std).float()).detach().numpy()

        # Define other parameters
        criterion = nn.CrossEntropyLoss()  # Cross-entropy loss for classification
        losses = torch.zeros(( runs))
        f1 = torch.zeros((runs))
        test_acc = torch.zeros((runs))
        train_acc = torch.zeros((runs))

        # Randomly sample indices
        sampled_indices = random.sample(range(len(encoded_data)), int(len(encoded_data)))

        # Take a random subset of the dataset using sampled indices
        subset_train = torch.tensor([encoded_data[i] for i in sampled_indices])
        subset_train_y_train = torch.tensor([y_train[i] for i in sampled_indices])

        # Perform one-hot encoding
        scalerY = OneHotEncoder(sparse_output=False)  # _output
        y_train_ohe = scalerY.fit_transform(subset_train_y_train)
        y_test_ohe = scalerY.transform(y_test)
        y_train_ohe = y_train_ohe.reshape(-1, 2)
        y_test_ohe = y_test_ohe.reshape(-1, 2)

        # Reshape one-hot encoded labels
        y_train_ohe = torch.tensor(y_train_ohe, dtype=torch.float32)
        y_test_ohe = torch.tensor(y_test_ohe, dtype=torch.float32)

        for i in range(runs):
            start_time = time.time()
            print(f'Run {i}\n, qbit: {q}')
            # Model
            model = TransformerClassifier(input_dim=numero_di_qubit)
            optimizer = optim.Adam(model.parameters(), lr=lr)  # Using Adam optimizer

            # # Count the number of parameters in the network
            # total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            # print("Total number of parameters in the network:", total_params)

            # Train the model
            for epoch in range(epochs):
                optimizer.zero_grad()
                outputs = model(subset_train.float())
                loss = criterion(outputs, y_train_ohe)
                loss.backward()
                optimizer.step()
                # if epoch % 5 == 0:
                #     print(f'epoch: {epoch} - loss: {loss.item()}')

            # Evaluate on training set
            with torch.no_grad():
                y_predict_train = model(subset_train.float())
                _, predicted_train = torch.max(y_predict_train, 1)
                train_acc[ i] = accuracy_score(subset_train_y_train.numpy(),
                                                                               predicted_train.numpy())

            # Evaluate on test set
            with torch.no_grad():
                y_predict_test = model(torch.tensor(encoded_data_test, dtype=torch.float32))
                _, predicted_test = torch.max(y_predict_test, 1)
                test_acc[ i] = accuracy_score(y_test, predicted_test)
                # print('Accuracy: ', accuracy_score(y_test, predicted_test))
                losses[i] = criterion(y_predict_test, y_test_ohe)
                f1[i] = f1_score(y_test, predicted_test)

        print('Total time: {:.2f} s'.format((time.time() - start_time)/runs))

        # Count the number of parameters in the network
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("Total number of parameters in the network:", total_params)

        # Separate percentage and accuracy values
        print(f'Mean train_acc: {train_acc.mean().tolist()}')
        print(f'Mean test_acc: {test_acc.mean().tolist()}')
        print(f'Mean loss: {losses.mean().tolist()}')
        print(f'Mean f1: {f1.mean().tolist()}')

