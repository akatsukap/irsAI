import os
import yaml
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim

from src.utils import set_seed
from src.data import get_cifar10_loaders
from src.model import SimpleCNN

def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main(config_path: str = "configs/baseline.yaml"):
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("runs", exist_ok=True)

    # Note: On Windows, num_workers > 0 requires main block protection, which we have.
    train_loader, test_loader = get_cifar10_loaders(
        data_dir=cfg["data_dir"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
    )

    model = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["train"]["lr"])

    print(f"Start training on {device}...")
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0

        for x, y in tqdm(train_loader, desc=f"epoch {epoch+1}/{cfg['train']['epochs']}"):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)

        train_acc = correct / total
        train_loss = loss_sum / total

        # Simple evaluation (test)
        model.eval()
        total, correct = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += x.size(0)
        test_acc = correct / total

        print(f"[epoch {epoch+1}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} test_acc={test_acc:.4f}")

    # Save
    out_path = "runs/simple_cnn_cifar10.pt"
    torch.save(model.state_dict(), out_path)
    print("saved:", out_path)

if __name__ == "__main__":
    main()
