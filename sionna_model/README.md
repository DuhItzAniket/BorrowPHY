# Sionna 5G NR PUSCH Neural Receiver Pipeline (`sionna_model/`)

This directory contains the Python offline training, ONNX export, TensorRT engine build command generation, and binary numerical parity vector pipeline for **BorrowPHY**.

## Quickstart

### 1. Generate local parity test vectors (CPU-only, zero dependencies)
```bash
python3 sionna_model/export_neural_rx.py --mode synthetic --profile compact --out-dir sionna_model/test_vectors
```

### 2. Train ResNet-2D Neural Receiver & Export ONNX (NVIDIA GPU / Colab+)
```bash
pip install sionna tensorflow tf2onnx onnx
python3 sionna_model/export_neural_rx.py --mode sionna --profile compact --train-steps 200 --out-dir sionna_model/artifacts
```

### 3. Compile TensorRT 10 FP16 Engine (`trtexec`)
```bash
trtexec \
  --onnx=sionna_model/artifacts/neural_rx.onnx \
  --saveEngine=sionna_model/artifacts/neural_rx_fp16.engine \
  --fp16 \
  --memPoolSize=workspace:2048MiB
```
