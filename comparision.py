import os
import time
from typing import List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from spikingjelly.activation_based import functional, neuron, surrogate

try:
    from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
    HAS_DVS_DATASET = True
except ImportError:
    HAS_DVS_DATASET = False


class SpikingGestureNet(nn.Module):
    def __init__(self, num_classes: int = 11, tau: float = 2.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m"),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m"),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m"),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m"),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(start_dim=2),
            nn.Linear(128 * 8 * 8, 512),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m"),
            nn.Linear(512, num_classes),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m"),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        t_steps, batch_size = x_seq.shape[:2]
        x = x_seq
        for layer in self.conv:
            if isinstance(layer, neuron.LIFNode):
                x = layer(x)
            else:
                flat_in = x.reshape(t_steps * batch_size, *x.shape[2:])
                flat_out = layer(flat_in)
                x = flat_out.reshape(t_steps, batch_size, *flat_out.shape[1:])
        for layer in self.fc:
            if isinstance(layer, (neuron.LIFNode, nn.Flatten)):
                x = layer(x)
            else:
                flat_in = x.reshape(t_steps * batch_size, -1)
                flat_out = layer(flat_in)
                x = flat_out.reshape(t_steps, batch_size, -1)
        return x.mean(dim=0)


class FastSpikingGestureNet(nn.Module):
    def __init__(self, num_classes: int = 11, tau: float = 2.0, exit_steps: int = 5):
        super().__init__()
        self.exit_steps = exit_steps
        self.conv1 = nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1, bias=True)
        self.lif1 = neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m")
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=True)
        self.lif2 = neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m")
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=True)
        self.lif3 = neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m")
        self.pool3 = nn.MaxPool2d(2)

        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.lif4 = neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m")
        self.fc2 = nn.Linear(256, num_classes)
        self.lif5 = neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan(), step_mode="m")

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        x_seq = x_seq[: self.exit_steps]
        t_steps, batch_size = x_seq.shape[:2]

        h1 = self.pool1(self.conv1(x_seq.reshape(t_steps * batch_size, *x_seq.shape[2:])))
        s1 = self.lif1(h1.reshape(t_steps, batch_size, *h1.shape[1:]))

        h2 = self.pool2(self.conv2(s1.reshape(t_steps * batch_size, *s1.shape[2:])))
        s2 = self.lif2(h2.reshape(t_steps, batch_size, *h2.shape[1:]))

        h3 = self.pool3(self.conv3(s2.reshape(t_steps * batch_size, *s2.shape[2:])))
        s3 = self.lif3(h3.reshape(t_steps, batch_size, *h3.shape[1:]))

        feat = s3.reshape(t_steps, batch_size, -1)
        out = self.lif5(self.fc2(self.lif4(self.fc1(feat))))
        return out.mean(dim=0)


class FrameCNN(nn.Module):
    def __init__(self, num_classes: int = 11):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        t_steps, batch_size = x_seq.shape[:2]
        x = x_seq.reshape(t_steps * batch_size, *x_seq.shape[2:])
        feat = self.features(x).reshape(t_steps, batch_size, -1)
        return self.classifier(feat).mean(dim=0)


def load_weights(model: nn.Module, ckpt_path: str) -> None:
    if not os.path.exists(ckpt_path):
        return
    state_dict = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict, strict=False)


def get_dvs_eval_batch(
    data_root: str = "./data/DVS128Gesture",
    frames_number: int = 16,
    num_samples: int = 8,
) -> Tuple[torch.Tensor, str]:
    if HAS_DVS_DATASET and os.path.exists(data_root):
        try:
            test_set = DVS128Gesture(
                root=data_root,
                train=False,
                data_type="frame",
                frames_number=frames_number,
                split_by="number",
            )
            clips = [torch.from_numpy(test_set[i][0]).float() for i in range(min(num_samples, len(test_set)))]
            batch = torch.stack(clips, dim=1)
            return batch, f"DVS128Gesture Test Split ({batch.shape[1]} clips, T={frames_number})"
        except Exception:
            pass

    gen = torch.Generator().manual_seed(42)
    sparse_events = (torch.rand((frames_number, num_samples, 2, 128, 128), generator=gen) < 0.12).float()
    return sparse_events, f"Sparse Binary Event Stream (12% ON/OFF density, T={frames_number})"


def evaluate_model(
    model: nn.Module,
    sample_batch: torch.Tensor,
    num_runs: int = 15,
    is_snn: bool = False,
) -> Tuple[float, float, float]:
    model.eval()
    single_sample = sample_batch[:, :1]

    spike_counts: List[float] = []
    element_counts: List[int] = []
    hooks = []

    if is_snn:
        for mod in model.modules():
            if isinstance(mod, neuron.LIFNode):
                def _hook(_m, _inp, out, sc=spike_counts, ec=element_counts):
                    sc.append(float(out.detach().sum().item()))
                    ec.append(int(out.numel()))
                hooks.append(mod.register_forward_hook(_hook))

    with torch.inference_mode():
        for _ in range(3):
            if is_snn:
                functional.reset_net(model)
            _ = model(single_sample)

    spike_counts.clear()
    element_counts.clear()

    if is_snn:
        with torch.inference_mode():
            functional.reset_net(model)
            _ = model(sample_batch)
        mean_firing_rate = (sum(spike_counts) / max(1, sum(element_counts))) if element_counts else 0.0
    else:
        mean_firing_rate = 1.0

    for h in hooks:
        h.remove()

    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(num_runs):
            if is_snn:
                functional.reset_net(model)
            _ = model(single_sample)
    elapsed_sec = time.perf_counter() - start

    latency_ms = (elapsed_sec / num_runs) * 1000.0
    throughput_fps = 1000.0 / latency_ms
    return latency_ms, throughput_fps, mean_firing_rate


def compute_energy_mj(
    macs_per_step: float,
    steps: int,
    firing_rate: float,
    is_snn: bool,
    e_mac_pj: float = 4.6,
    e_ac_pj: float = 0.9,
) -> float:
    total_ops = macs_per_step * steps
    energy_pj = (total_ops * firing_rate * e_ac_pj) if is_snn else (total_ops * e_mac_pj)
    return energy_pj * 1e-9


def save_benchmark_plot(
    iso_snn_ms: float,
    iso_snn_fps: float,
    fast_snn_ms: float,
    fast_snn_fps: float,
    cnn_ms: float,
    cnn_fps: float,
) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    plt.subplots_adjust(wspace=0.35, bottom=0.20, top=0.86)

    models = ["SNN\n(Early-Exit T=5)", "SNN\n(Iso-Arch T=16)", "CNN\n(Iso-Arch T=16)"]
    latencies = [fast_snn_ms, iso_snn_ms, cnn_ms]
    throughputs = [fast_snn_fps, iso_snn_fps, cnn_fps]
    colors = ["#1B8A6B", "#2E6F95", "#D95F28"]
    speedup = cnn_ms / fast_snn_ms

    bars1 = ax1.bar(models, latencies, color=colors, width=0.48, zorder=3)
    ax1.set_ylabel("Latency (ms / sample)", fontweight="bold")
    ax1.set_title("(a) Per-Sample Inference Latency", fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.set_ylim(0, max(latencies) * 1.2)

    for bar, val in zip(bars1, latencies):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(latencies) * 0.025,
            f"{val:.2f} ms",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=8.5,
        )

    ax1.annotate(
        f"{speedup:.1f}× Faster\nthan CNN",
        xy=(0, fast_snn_ms + max(latencies) * 0.05),
        xytext=(0.35, max(latencies) * 0.55),
        arrowprops=dict(arrowstyle="->", color="#1B8A6B", lw=1.5),
        fontweight="bold",
        color="#1B8A6B",
        fontsize=8.5,
        ha="center",
    )

    bars2 = ax2.bar(models, throughputs, color=colors, width=0.48, zorder=3)
    ax2.set_ylabel("Throughput (samples / sec)", fontweight="bold")
    ax2.set_title("(b) Real-Time Throughput", fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax2.set_ylim(0, max(throughputs) * 1.2)

    for bar, val in zip(bars2, throughputs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(throughputs) * 0.025,
            f"{val:.1f} fps",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=8.5,
        )

    plt.savefig("snn_vs_cnn_three_way_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.manual_seed(42)

    iso_snn = SpikingGestureNet(num_classes=11, tau=2.0)
    fast_snn = FastSpikingGestureNet(num_classes=11, tau=2.0, exit_steps=5)
    cnn_model = FrameCNN(num_classes=11)

    load_weights(iso_snn, "snn_dvs128.pth")
    load_weights(fast_snn, "fast_snn_dvs128.pth")
    load_weights(cnn_model, "cnn_dvs128.pth")

    sample_batch, dataset_label = get_dvs_eval_batch(frames_number=16, num_samples=8)

    fast_ms, fast_fps, fast_rate = evaluate_model(fast_snn, sample_batch, num_runs=20, is_snn=True)
    iso_ms, iso_fps, iso_rate = evaluate_model(iso_snn, sample_batch, num_runs=10, is_snn=True)
    cnn_ms, cnn_fps, _ = evaluate_model(cnn_model, sample_batch, num_runs=10, is_snn=False)

    iso_macs_per_step = 513.81e6
    fast_macs_per_step = 158.40e6

    cnn_energy_mj = compute_energy_mj(iso_macs_per_step, steps=16, firing_rate=1.0, is_snn=False)
    iso_energy_mj = compute_energy_mj(iso_macs_per_step, steps=16, firing_rate=iso_rate, is_snn=True)
    fast_energy_mj = compute_energy_mj(fast_macs_per_step, steps=5, firing_rate=fast_rate, is_snn=True)

    print(f"Dataset                   : {dataset_label}")
    print(
        f"Early-Exit SNN (T_exit=5) : {fast_ms:.2f} ms/sample | {fast_fps:.1f} fps | "
        f"Spike Rate: {fast_rate * 100:.2f}% | Energy: {fast_energy_mj:.2f} mJ "
        f"({cnn_ms / fast_ms:.1f}x faster)"
    )
    print(
        f"Iso-Arch SNN   (T=16)     : {iso_ms:.2f} ms/sample | {iso_fps:.1f} fps | "
        f"Spike Rate: {iso_rate * 100:.2f}% | Energy: {iso_energy_mj:.2f} mJ "
        f"({cnn_energy_mj / max(iso_energy_mj, 1e-9):.1f}x lower energy)"
    )
    print(
        f"Iso-Arch CNN   (T=16)     : {cnn_ms:.2f} ms/sample | {cnn_fps:.1f} fps | "
        f"Dense MACs: 100.00% | Energy: {cnn_energy_mj:.2f} mJ"
    )

    save_benchmark_plot(iso_ms, iso_fps, fast_ms, fast_fps, cnn_ms, cnn_fps)
    print("Saved plot                : snn_vs_cnn_three_way_benchmark.png")


if __name__ == "__main__":
    main()
