import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import spikingjelly.datasets as sj_datasets
import spikingjelly.datasets.dvs128_gesture as sj_dvs
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
from spikingjelly.datasets import NeuromorphicDatasetFolder
from spikingjelly.activation_based import neuron, layer, functional, surrogate

DVS128Gesture.resource_url_md5 = staticmethod(lambda: [])
DVS128Gesture.downloadable = staticmethod(lambda: True)
DVS128Gesture.extract_downloaded_files = staticmethod(lambda *args, **kwargs: None)

NeuromorphicDatasetFolder.resource_url_md5 = staticmethod(lambda: [])
NeuromorphicDatasetFolder.downloadable = staticmethod(lambda: True)
NeuromorphicDatasetFolder.extract_downloaded_files = staticmethod(lambda *args, **kwargs: None)



class SpikingGestureNet(nn.Module):
    def __init__(self, num_classes=11, tau=2.0):
        super().__init__()
        surr_func = surrogate.ATan()

        self.features = nn.Sequential(
            layer.Conv2d(2, 32, kernel_size=3, stride=1, padding=1, bias=False),
            layer.BatchNorm2d(32),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func),
            layer.MaxPool2d(2, 2),

            layer.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            layer.BatchNorm2d(64),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func),
            layer.MaxPool2d(2, 2),

            layer.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            layer.BatchNorm2d(128),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func),
            layer.MaxPool2d(2, 2),

            layer.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            layer.BatchNorm2d(128),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func),
            layer.MaxPool2d(2, 2),

            layer.Flatten()
        )

        self.classifier = nn.Sequential(
            layer.Dropout(0.5),
            layer.Linear(128 * 8 * 8, 512, bias=False),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func),
            layer.Dropout(0.5),
            layer.Linear(512, num_classes, bias=False),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func)
        )

    def forward(self, x: torch.Tensor):
        x = self.features(x)
        out_spikes = self.classifier(x)
        return out_spikes.mean(dim=0)



def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    T = 16
    batch_size = 16
    epochs = 40
    lr = 1e-3
    data_dir = "./data/DVS128Gesture"


    extract_dir = os.path.join(data_dir, "extract")
    nested_link = os.path.join(extract_dir, "DvsGesture")
    if os.path.exists(extract_dir) and not os.path.exists(nested_link):
        try:
            os.symlink(".", nested_link)
        except OSError:
            pass

    print("Loading and preparing DVS128 Gesture dataset...")
    train_dataset = DVS128Gesture(
        root=data_dir,
        train=True,
        data_type='frame',
        frames_number=T,
        split_by='number'
    )
    test_dataset = DVS128Gesture(
        root=data_dir,
        train=False,
        data_type='frame',
        frames_number=T,
        split_by='number'
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    net = SpikingGestureNet(num_classes=11).to(device)
    functional.set_step_mode(net, step_mode='m')

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print("Beginning training...")
    for epoch in range(epochs):
        net.train()
        train_loss, train_acc, total = 0.0, 0.0, 0

        for frames, targets in train_loader:
            optimizer.zero_grad()
            frames = frames.transpose(0, 1).to(device, dtype=torch.float32)
            targets = targets.to(device)

            out_fr = net(frames)
            loss = criterion(out_fr, targets)
            loss.backward()
            optimizer.step()

            functional.reset_net(net)

            train_loss += loss.item() * targets.size(0)
            train_acc += (out_fr.argmax(1) == targets).sum().item()
            total += targets.size(0)

        scheduler.step()

        net.eval()
        val_acc, val_total = 0.0, 0
        with torch.no_grad():
            for frames, targets in test_loader:
                frames = frames.transpose(0, 1).to(device, dtype=torch.float32)
                targets = targets.to(device)

                out_fr = net(frames)
                val_acc += (out_fr.argmax(1) == targets).sum().item()
                val_total += targets.size(0)
                functional.reset_net(net)

        print(f"Epoch {epoch+1:02d} | "
              f"Train Loss: {train_loss/total:.4f} | "
              f"Train Acc: {100 * train_acc/total:.2f}% | "
              f"Test Acc: {100 * val_acc/val_total:.2f}%")


if __name__ == "__main__":
    main()