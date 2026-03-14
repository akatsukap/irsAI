from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_cifar10_loaders(data_dir: str, batch_size: int, num_workers: int):
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_ds  = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    # Windows environment usually has issues with num_workers > 0 in standard python shell due to creating subprocesses.
    # But usually okay in scripts if guarded by if __name__ == "__main__":
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader
