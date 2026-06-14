import torch

from data.dataset import train_loader, test_loader
from model import model, device, optim, criterion
from test import test


def train(epochs, model, device, optim, criterion, train_loader):
    model.train()

    for epoch in range(epochs):
        training_loss = 0

        for i, l in train_loader:
            i, l = i.to(device), l.to(device)

            optim.zero_grad()
            outputs = model(i)
            loss = criterion(outputs, l)

            loss.backward()
            optim.step()

            training_loss += loss.item()

        print(f"Epoch: {epoch+1}/{epochs}, Training Loss: {training_loss/len(train_loader):.4f}")
        torch.save(model.state_dict(), "dermascan_model.pth")


if __name__ == "__main__":
    print("Training...")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    train(30, model, device, optim, criterion, train_loader)
    test(model, test_loader, device)
