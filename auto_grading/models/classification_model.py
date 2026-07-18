import copy

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.preprocessing import StandardScaler


class ClassificationModel(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, hidden_size3, num_classes):
        super(ClassificationModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.bn1 = nn.BatchNorm1d(hidden_size1)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2)

        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.bn2 = nn.BatchNorm1d(hidden_size2)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)

        self.fc3 = nn.Linear(hidden_size2, hidden_size3)
        self.bn3 = nn.BatchNorm1d(hidden_size3)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.2)

        self.fc4 = nn.Linear(hidden_size3, num_classes)

    def forward(self, x):
        x = self.relu1(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        x = self.relu2(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        x = self.relu3(self.bn3(self.fc3(x)))
        x = self.dropout3(x)
        return self.fc4(x)


def _prepare_features(items, labels, calculator):
    X, y = [], []
    for item, label in zip(items, labels):
        X.append(calculator.calculate_features(item))
        y.append(label)

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=int)
    return X, y


def fit_model(X_train, y_train, calculator, device, X_val=None, y_val=None, max_epochs=20000, patience=200):
    X_train_feat, y_train_arr = _prepare_features(X_train, y_train, calculator)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_feat)

    if X_val is not None and y_val is not None:
        X_val_feat, y_val_arr = _prepare_features(X_val, y_val, calculator)
        X_val_scaled = scaler.transform(X_val_feat)
    else:
        X_val_scaled = None
        y_val_arr = None

    input_size = len(X_train_scaled[0])
    model = ClassificationModel(input_size=input_size, hidden_size1=64, hidden_size2=32, hidden_size3=16, num_classes=5).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train_arr, dtype=torch.long).to(device)

    best_state = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    if X_val_scaled is not None and y_val_arr is not None:
        X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
        y_val_tensor = torch.tensor(y_val_arr, dtype=torch.long).to(device)
    else:
        X_val_tensor = None
        y_val_tensor = None

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()

        if X_val_tensor is not None and y_val_tensor is not None:
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_tensor)
                val_loss = criterion(val_outputs, y_val_tensor)
            val_loss_value = float(val_loss.item())
            if val_loss_value < best_val_loss - 1e-6:
                best_val_loss = val_loss_value
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if (epoch + 1) % 100 == 0 or epochs_without_improvement >= patience:
                print(f"Epoch [{epoch + 1}/{max_epochs}], Train Loss: {loss.item():.4f}, Val Loss: {val_loss_value:.4f} (best val loss so far: {best_val_loss:.4f})")

            if epochs_without_improvement >= patience:
                break
        else:
            if (epoch + 1) % 100 == 0:
                print(f"Epoch [{epoch + 1}/{max_epochs}], Loss: {loss.item():.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Training finished. Best validation loss: {best_val_loss:.4f}")
    else:
        print(f"Training finished. Validation loss: {val_loss_value:.4f}")

    return model, scaler