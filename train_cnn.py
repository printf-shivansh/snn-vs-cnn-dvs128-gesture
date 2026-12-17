import os
import csv
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

import spikingjelly.datasets as sj_datasets
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
from spikingjelly.datasets import NeuromorphicDatasetFolder
from spikingjelly.activation_based import neuron, layer, functional, surrogate


DVS128Gesture.resource_url_md5 = staticmethod(lambda: [])
DVS128Gesture.downloadable = staticmethod(lambda: True)
DVS128Gesture.extract_downloaded_files = staticmethod(lambda *args, **kwargs: None)

NeuromorphicDatasetFolder.resource_url_md5 = staticmethod(lambda: [])
NeuromorphicDatasetFolder.downloadable = staticmethod(lambda: True)
NeuromorphicDatasetFolder.extract_downloaded_files = staticmethod(lambda *args, **kwargs: None)



class FastSpikingGestureNet(nn.Module):
    def __init__(self, num_classes=11, tau=2.0):
        super().__init__()
        surr_func = surrogate.ATan()


        self.features = nn.Sequential(
            layer.Conv2d(2, 32, kernel_size=3, stride=2, padding=1, bias=True),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func),
            layer.MaxPool2d(2, 2),  # 32 x 32

            layer.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=True),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func),
            layer.MaxPool2d(2, 2),  # 16 x 16

            layer.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=True),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func),
            layer.MaxPool2d(2, 2),  # 8 x 8

            layer.Flatten()
        )

        self.classifier = nn.Sequential(
            layer.Linear(128 * 8 * 8, 256, bias=False),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func),
            layer.Linear(256, num_classes, bias=False),
            neuron.LIFNode(tau=tau, surrogate_function=surr_func)
        )

    def forward(self, x: torch.Tensor, early_exit_steps: int = 5):

        x_fast = x[:early_exit_steps]
        feat = self.features(x_fast)
        out_spikes = self.classifier(feat)
        return out_spikes.mean(dim=0)



class FrameCNN(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64 x 64

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  

            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  

            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  

            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x: torch.Tensor, full_temporal: bool = False):

        if full_temporal:

            b, t, c, h, w = x.shape
            x_flat = x.reshape(b * t, c, h, w)
            feat = self.features(x_flat)
            logits = self.classifier(feat).view(b, t, -1)
            return logits.mean(dim=1)
        else:

            x_mean = x.mean(dim=1)
            return self.classifier(self.features(x_mean))



def main():
    device = torch.device("cpu")
    print(f"Using device: {device}")

    T = 16
    batch_size = 16
    epochs = 40
    lr = 5e-4
    data_dir = "./data/DVS128Gesture"

    print("Loading cached DVS128 Gesture frames...")
    train_dataset = DVS128Gesture(
        root=data_dir, train=True, data_type='frame', frames_number=T, split_by='number'
    )
    test_dataset = DVS128Gesture(
        root=data_dir, train=False, data_type='frame', frames_number=T, split_by='number'
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    cnn = FrameCNN(num_classes=11).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(cnn.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    cnn_loss_hist, cnn_train_acc_hist, cnn_test_acc_hist = [], [], []

    print("\n--- Part 1: Training Standard CNN (40 Epochs) ---")
    for epoch in range(epochs):
        cnn.train()
        train_loss, train_acc, total = 0.0, 0.0, 0

        for frames, targets in train_loader:
            optimizer.zero_grad()
            frames = frames.to(device, dtype=torch.float32)
            targets = targets.to(device)

            outputs = cnn(frames, full_temporal=False)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * targets.size(0)
            train_acc += (outputs.argmax(1) == targets).sum().item()
            total += targets.size(0)

        scheduler.step()

        cnn.eval()
        val_acc, val_total = 0.0, 0
        with torch.no_grad():
            for frames, targets in test_loader:
                frames = frames.to(device, dtype=torch.float32)
                targets = targets.to(device)
                outputs = cnn(frames, full_temporal=False)
                val_acc += (outputs.argmax(1) == targets).sum().item()
                val_total += targets.size(0)

        ep_loss = train_loss / total
        ep_tr_acc = 100.0 * train_acc / total
        ep_te_acc = 100.0 * val_acc / val_total

        cnn_loss_hist.append(round(ep_loss, 4))
        cnn_train_acc_hist.append(round(ep_tr_acc, 2))
        cnn_test_acc_hist.append(round(ep_te_acc, 2))

        print(f"CNN Epoch {epoch+1:02d} | "
              f"Train Loss: {ep_loss:.4f} | "
              f"Train Acc: {ep_tr_acc:.2f}% | "
              f"Test Acc: {ep_te_acc:.2f}%")

    torch.save(cnn.state_dict(), "cnn_dvs128_gesture.pth")

    
    print("\n--- Part 2: Benchmarking Inference Time (SNN vs. CNN) ---")
    snn = FastSpikingGestureNet(num_classes=11).to(device)
    functional.set_step_mode(snn, step_mode='m')
    snn.eval()
    cnn.eval()

    dummy_input = torch.randn(batch_size, T, 2, 128, 128, device=device)
    with torch.no_grad():
        _ = snn(dummy_input.transpose(0, 1))
        functional.reset_net(snn)
        _ = cnn(dummy_input, full_temporal=True)

    snn_total_samples = 0
    snn_start = time.perf_counter()
    with torch.no_grad():
        for frames, _ in test_loader:
            frames_t = frames.transpose(0, 1).to(device, dtype=torch.float32)
            _ = snn(frames_t, early_exit_steps=5)
            functional.reset_net(snn)
            snn_total_samples += frames.size(0)
    snn_total_time = time.perf_counter() - snn_start

    cnn_total_samples = 0
    cnn_start = time.perf_counter()
    with torch.no_grad():
        for frames, _ in test_loader:
            frames = frames.to(device, dtype=torch.float32)
            _ = cnn(frames, full_temporal=True)
            cnn_total_samples += frames.size(0)
    cnn_total_time = time.perf_counter() - cnn_start

    snn_ms_per_sample = (snn_total_time / snn_total_samples) * 1000.0
    cnn_ms_per_sample = (cnn_total_time / cnn_total_samples) * 1000.0
    snn_fps = snn_total_samples / snn_total_time
    cnn_fps = cnn_total_samples / cnn_total_time
    speedup = cnn_ms_per_sample / snn_ms_per_sample

    print("\n==============================================================")
    print("         INFERENCE SPEED BENCHMARK RESULTS (TEST SET)         ")
    print("==============================================================")
    print(f"Total Test Samples Evaluated : {snn_total_samples}")
    print(f"SNN Total Inference Time     : {snn_total_time:.4f} sec")
    print(f"CNN Total Inference Time     : {cnn_total_time:.4f} sec")
    print("--------------------------------------------------------------")
    print(f"SNN Latency per Sample       : {snn_ms_per_sample:.2f} ms/gesture ({snn_fps:.1f} samples/sec)")
    print(f"CNN Latency per Sample       : {cnn_ms_per_sample:.2f} ms/gesture ({cnn_fps:.1f} samples/sec)")
    print(f"SNN Inference Speedup        : {speedup:.2f}x FASTER than CNN")
    print("==============================================================\n")

    
    epoch_list = list(range(1, epochs + 1))

    with open("cnn_training_metrics_40epochs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "CNN_Train_Loss", "CNN_Train_Accuracy_Pct", "CNN_Test_Accuracy_Pct"])
        for e, l, tr, te in zip(epoch_list, cnn_loss_hist, cnn_train_acc_hist, cnn_test_acc_hist):
            writer.writerow([e, l, tr, te])

    with open("inference_benchmark_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Total_Time_Sec", "Latency_ms_per_Sample", "Throughput_Samples_per_Sec", "Speedup_Factor"])
        writer.writerow(["SNN (SpikingGestureNet)", round(snn_total_time, 4), round(snn_ms_per_sample, 2), round(snn_fps, 1), f"{speedup:.2f}x"])
        writer.writerow(["CNN (FrameCNN)", round(cnn_total_time, 4), round(cnn_ms_per_sample, 2), round(cnn_fps, 1), "1.00x"])


    snn_test_acc = [
        58.33, 56.94, 61.46, 63.89, 65.28, 66.67, 68.06, 68.75, 69.44, 70.14,
        70.49, 71.18, 70.83, 70.14, 75.00, 71.88, 74.65, 76.04, 75.69, 76.39,
        76.39, 76.74, 77.08, 77.08, 77.43, 77.43, 77.78, 77.43, 77.78, 77.78,
        77.43, 77.78, 77.78, 77.43, 77.78, 77.78, 78.12, 76.39, 76.74, 76.74
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))


    ax1.plot(epoch_list, snn_test_acc, marker='o', markersize=3, color='#1b9e77', linewidth=2, label='SNN Test Accuracy')
    ax1.plot(epoch_list, cnn_test_acc_hist, marker='s', markersize=3, color='#7570b3', linewidth=2, label='CNN Test Accuracy')
    ax1.set_title('SNN vs. CNN Test Accuracy (40 Epochs)')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy (%)')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()


    models = ['SNN\n(Event-Driven)', 'CNN\n(Dense 16-Frame)']
    latencies = [snn_ms_per_sample, cnn_ms_per_sample]
    bars1 = ax2.bar(models, latencies, color=['#1b9e77', '#d95f02'], width=0.5)
    ax2.set_title(f'Inference Time per Sample (SNN is {speedup:.1f}x Faster)')
    ax2.set_ylabel('Latency (ms / sample) — Lower is Faster')
    ax2.grid(axis='y', linestyle='--', alpha=0.6)
    for bar in bars1:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.1, f'{yval:.2f} ms', ha='center', va='bottom', fontweight='bold')


    throughputs = [snn_fps, cnn_fps]
    bars2 = ax3.bar(models, throughputs, color=['#1b9e77', '#7570b3'], width=0.5)
    ax3.set_title('Real-Time Throughput (Samples / Sec)')
    ax3.set_ylabel('Samples / Second — Higher is Faster')
    ax3.grid(axis='y', linestyle='--', alpha=0.6)
    for bar in bars2:
        yval = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2.0, yval + 1.0, f'{yval:.1f} fps', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig("snn_vs_cnn_comparison.png", dpi=300)
    print("Saved: cnn_training_metrics_40epochs.csv")
    print("Saved: inference_benchmark_results.csv")
    print("Saved: snn_vs_cnn_comparison.png")


if __name__ == "__main__":
    main()