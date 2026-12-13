# Sionna 5G NR PUSCH Neural Receiver Pipeline (`sionna_model/`)

Offline training, ONNX export (FP32 & strongly-typed FP16), TensorRT 10/11 engine compilation, Python GPU baselines, and real 3GPP CDL-C + 5G NR LDPC coded BLER evaluation for **BorrowPHY**.

## Scripts Overview

| Script | Purpose |
|---|---|
| `export_neural_rx.py` | Trains/exports the 5G NR PUSCH ResNet-2D neural receiver (`compact` 6 RB, `51rb` 20 MHz, `273rb` 100 MHz) to ONNX (FP32 & strongly-typed FP16) and dumps binary test vectors (`iq_input.bin`, `llr_expected.bin`). Supports `--mode synthetic` for CPU-only CI. |
| `bench_python_sionna.py` | Measures native Python Sionna Eager and `@tf.function` Graph GPU throughput & latency baselines across all three 5G NR bandwidth profiles. |
| `eval_bler_snr.py` | Sweeps `-5 dB` to `+15 dB` SNR comparing FP32 ONNX vs. BorrowPHY TensorRT LLRs over 3.63M uncoded bits (`99.994%–99.999%` bit agreement). |
| `eval_cdlc_ldpc_bler.py` | Trains a 4-block BatchNorm-folded DeepRx receiver (`[Re(Y), Im(Y), Re(H_raw), Im(H_raw)]`) on **3GPP TR 38.901 CDL-C (`30 m/s`, `3.5 GHz`, `300 ns`)**, exports strongly-typed FP16 ONNX + TensorRT 11 engine, and evaluates **5G NR LDPC (`R=0.5`) coded BLER** vs. classical LS+LMMSE. |

## Quickstart

### 1. Local CPU Parity Vector Generation (Zero External Dependencies)
```bash
python3 sionna_model/export_neural_rx.py \
  --mode synthetic --profile compact \
  --out-dir sionna_model/test_vectors
```

### 2. Train & Export Strongly-Typed FP16 ONNX + TensorRT 11 Engine (NVIDIA GPU)
```bash
pip install sionna onnx onnxruntime
python3 sionna_model/export_neural_rx.py \
  --mode sionna --profile compact --train-steps 200 --fp16-onnx \
  --out-dir sionna_model/artifacts_fp16

# TensorRT 11+ (uses --stronglyTyped on natively typed FP16 ONNX)
trtexec \
  --onnx=sionna_model/artifacts_fp16/neural_rx_fp16.onnx \
  --saveEngine=sionna_model/artifacts_fp16/neural_rx_fp16.engine \
  --stronglyTyped \
  --memPoolSize=workspace:2048MiB
```

### 3. Run Real 3GPP CDL-C (`30 m/s`) + 5G NR LDPC Coded BLER Evaluation
```bash
python3 sionna_model/eval_cdlc_ldpc_bler.py \
  --train-steps 250 --eval-blocks 200 \
  --out-dir sionna_model/artifacts_cdlc \
  --csv docs/results/cdlc_ldpc_bler.csv
```
