# Neuromorphic Event-Based Gesture Recognition (SNN vs. CNN)

Benchmarking Spiking Neural Networks (LIF neurons, ATan surrogate gradients) against an iso-architecture 16-frame CNN baseline on the DVS128 Gesture dataset using PyTorch and SpikingJelly.

## Key Results
- Test Accuracy: 78.12% (SNN, T=16) vs. 88.19% (CNN, T=16)
- Energy Efficiency (45 nm MAC/AC model): 1.09 mJ (SNN) vs. 37.82 mJ (CNN) (~34.6x reduction)
- Early-Exit Variant (FastSpikingGestureNet, T=5): 4.02 ms/sample (~248.8 fps, ~31.3x CPU speedup) at 0.34 mJ estimated energy

## Benchmark Plot
![SNN vs CNN Three-Way Benchmark](snn_vs_cnn_three_way_benchmark.png)

## Run
    python comparision.py
