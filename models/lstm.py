import numpy as np
import copy

import torch 
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from src.config import settings

class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, drop_prob=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = nn.Dropout(drop_prob)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=drop_prob if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(self.dropout(out[:, -1, :]))
        return out

def fit(model, train_loader, val_loader, y_scaler=None, lr=settings.LEARNING_RATE, epochs=settings.EPOCHS, device=settings.device, patience=20):
    model.to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    best_metrics =None
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(X)
            loss = loss_fn(outputs, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * X.size(0)
        train_loss /= len(train_loader.dataset)

        metrics, val_loss = lstm_evaluate(model, val_loader, loss_fn, y_scaler=y_scaler, device=device)

        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            best_metrics = metrics
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                print(f"Best val loss: {best_val_loss} -- Metrics: {best_metrics}")
                break

    model.load_state_dict(best_weights)
    return model, best_metrics

from src.evaluate import evaluate

def lstm_evaluate(model, data_loader, loss_fn, y_scaler=None, device=settings.device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        val_loss=0
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            loss = loss_fn(outputs, y)
            preds.append(outputs.cpu().numpy())
            trues.append(y.cpu().numpy())
            val_loss+=loss.item()*X.size(0)
        val_loss /= len(data_loader.dataset)
    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(trues, axis=0)

    if y_scaler is not None:
        y_pred = y_scaler.inverse_transform(y_pred)
        y_true = y_scaler.inverse_transform(y_true)

    y_pred = np.maximum(y_pred, 0)
    return evaluate(y_true, y_pred), val_loss


def lstm_predict(model, test_loader, device=settings.device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            predictions.append(outputs.cpu().numpy())
    return np.concatenate(predictions)


if __name__ == "__main__":
    import pandas as pd
    from src.features import prepare_sequence_df, create_sequences, split_xy
    from src.storage import load_df
    
    from src.train import temporal_split
    # print(model)
    df = load_df(settings.DATA_PATH)
    df = prepare_sequence_df(df)
    train, val, test = temporal_split(df)
    X_train_raw, y_train_raw = split_xy(train)
    X_scaler=StandardScaler().fit(X_train_raw)
    y_scaler = StandardScaler().fit(y_train_raw)

    X_train, y_train = create_sequences(train, x_scaler=X_scaler, y_scaler=y_scaler)
    X_val, y_val = create_sequences(val, x_scaler=X_scaler, y_scaler=y_scaler)
    X_test, y_test = create_sequences(test, x_scaler=X_scaler, y_scaler=y_scaler)

    

    train_loader = DataLoader(SequenceDataset(X_train, y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(SequenceDataset(X_val, y_val), batch_size=64, shuffle=False)
    test_loader = DataLoader(SequenceDataset(X_test, y_test), batch_size=64, shuffle=False)

    model = LSTMModel(X_train.shape[-1], 32, 2, y_train.shape[-1])
    model, metrics = fit(model, train_loader, val_loader, y_scaler=y_scaler, lr=settings.LEARNING_RATE, epochs=settings.EPOCHS, device=settings.device, patience=7)