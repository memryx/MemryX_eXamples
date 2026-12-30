# Causal token proposals with an MX3 and Qwen3.5-4B

## Overview

Can a small network on an MX3 replace some of the second calls to a language model's multi-token prediction (MTP) layer? This example trains three parallel classifiers on local continuations. The GPU runs the checkpoint's own first MTP prediction. When the MX3 agrees with that prediction, its second suggestion can take the place of the next MTP call. The full model checks each ID before committing it.

| Property | Details |
|---|---|
| Model | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) with one embedded MTP layer and a separately trained 394,432-parameter head |
| Model type | Greedy text generation with a three-horizon auxiliary classifier |
| Framework | PyTorch, Transformers, ONNX opset 13, MemryX Neural Compiler 2.1.0 and the C++ shared runtime |
| Model source | Local checkpoint supplied by the reader. [Teacher prompts](src/python/prompts.py) and [training recipe](src/python/train.py) are included |
| Pre-compiled DFP | Build locally from the trained ONNX file. The generated `models/` directory is ignored by the repository |
| Input | One host FP32 vector of length 768, ONNX `[1,768]`, accelerator layout `[1,1,1,768]` |
| Output | One FP32 vector with three consecutive 256-way score groups |
| License | [MIT for this example](LICENSE.md) and [third-party licenses](#third-party-licenses) |

The small network does not tokenize text. The host uses the exact tokenizer for this revision. The adapter checks the tokenizer files, configuration, chat template, index and both weight shards. Other checkpoint and tokenizer pairs require their own training and validation.

## Requirements

* A four-chip MX3 on Windows x64, a running [MXA Manager in shared mode](https://developer.memryx.com/2p1/runtime/usage/shared_local.html) and a matching [Windows SDK and firmware](https://developer.memryx.com/get_started/install_windows.html). The bridge targets SDK 2.1, device 0, one four-chip board and the standard installation directory. Coordinate an idle window. A failed identity or thermal read stops the run.
* An existing [Neural Compiler 2.1.0](https://developer.memryx.com/2p1/tools/neural_compiler.html) environment on Linux or WSL. The compiler host needs only the small ONNX model.
* Visual Studio 2022 with x64 C++ tools, an idle BF16-capable CUDA GPU with at least 12 GiB free and at least 14 GiB available system RAM. Run one workload at a time. The reference used a 16 GiB RTX 4060 Ti.
* The GPU environment used Python 3.10.11, torch 2.11.0+cu128, Transformers 5.4.0, tokenizers 0.22.2, safetensors 0.7.0, NumPy 2.2.6 and psutil 7.2.2. Use this Transformers version because its cache APIs are version-specific. The measured model used eager attention and the PyTorch recurrent implementation. Extra fused kernels may change numerical results.
* The CPU training environment used Python 3.13.6, torch 2.6.0+cpu, NumPy 1.26.4, ONNX 1.20.1 and ONNX Runtime 1.24.2. Both environments can use local assets offline. The scripts do not download weights or run remote model code.

## Running the application

Start in this example directory in a Visual Studio x64 developer PowerShell session. Set `$GpuPython` and `$FitPython` to the respective interpreters, `$Checkpoint` to the directory of the pinned local model, and `$IdleGpu` to the selected GPU UUID. Use fresh directories for subsequent runs. Check the exit code at each step.

### 1. Run the CPU tests and build the Windows bridge

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:CUDA_VISIBLE_DEVICES = $IdleGpu
& $GpuPython -B -m unittest discover -s .\src\python -v
$Sdk = Join-Path $env:ProgramFiles "MemryX"
New-Item -ItemType Directory -Path .\build, .\models -Force | Out-Null
Push-Location .\build
cl.exe /nologo /std:c++17 /O2 /EHsc /MD /LD /I"$Sdk\include" ..\src\cpp\bridge.cpp /link /LIBPATH:"$Sdk\lib" memx-accl.lib udriver.lib /OUT:proposal_bridge.dll
Pop-Location
```

The CPU tests exercise the position and rejection rules on a tiny random fixture. They provide no evidence of model quality or hardware execution.

### 2. Collect local teacher states and train

```powershell
& $GpuPython -B .\src\python\capture_qwen.py $Checkpoint .\models\teacher
& $FitPython -B .\src\python\train.py .\models\teacher .\models\head
```

The teacher uses 192 original training prompts and 24 disjoint calibration prompts. Generation is greedy with thinking disabled and a 32-token cap. Equal-length batches of at most eight avoid padding. The training labels start **one token after** the token predicted by each recorded state. No test prompt enters the fit. Keep teacher states local.

The MLP has widths 768, 256, 192 and 768. Training uses CPU AdamW, seed 723, 256-row batches, learning rate 0.0025, weight decay 0.02 and training-only dropout 0.12. The epoch with the lowest calibration cross-entropy is exported. Training stops after four epochs without improvement or at the epoch limit. The export checks 64 calibration rows against ONNX Runtime.

### 3. Compile the small head

In the installed compiler environment, enter the same example directory with the generated model visible there and run

```bash
mx_nc --version
mx_nc -m models/head/proposer.onnx --dfp_fname models/head/proposer.dfp -c 4 -v --sim_dfp
```

The optional simulator section was included in the measured build. `run.py` uses the hardware runtime for `--backend mx3`. Run the compiler on a new output path. Keep each DFP with its own `model.json`, `weights.npz` and calibration arrays. Record the SHA-256 at build time. Recompiling may change the binary digest.

### 4. Compare with the full target

Run the CPU proposer comparison first. The target and MTP layer still use the GPU. For the device comparison, use the digest of your trusted just-built DFP. Do not use a downloaded DLL or change the firmware to run this example.

```powershell
& $GpuPython -B .\src\python\run.py $Checkpoint .\models\head .\models\cpu.json --backend cpu
$Dfp = ".\models\head\proposer.dfp"
$BuildHash = (Get-FileHash -Algorithm SHA256 $Dfp).Hash
& $GpuPython -B .\src\python\run.py $Checkpoint .\models\head .\models\mx3.json --backend mx3 --bridge .\build\proposal_bridge.dll --dfp $Dfp --dfp-sha256 $BuildHash
```

The C++ bridge uses `MxAcclMT` with a shared device handle and checks the port counts and element counts. The Python adapter checks each file digest and tests calibration outputs before timing. A failed request terminates the benchmark. There is no CPU fallback for the MX3 lane. Use only a report marked `complete` and `all_equal`, with a successful process exit, nonzero device calls and `context.closed` for the hardware run. Inspect `summary` and the per-request `rows`. Use `--repeats 3` to extend the matched warm comparison.

### Optional two-machine measurement

If the GPU and the MX3 are in different machines, capture inputs with the CPU head, score those fixed inputs on the MX3, then check the recorded scores with a fresh target. For your own trusted runs, keep the archives local and private. The archives contain model activations. Use the same prompt order, checkpoint and numerical settings for both GPU runs.

On the GPU machine, save the capture and take its SHA-256 from `context.capture` in the completed report.

```powershell
& $GpuPython -B .\src\python\run.py $Checkpoint .\models\head .\models\capture.json --backend cpu --capture .\models\input.npz
```

For the MX3 machine, stage only the example code, capture, small ONNX and matching DFP. Build the bridge locally. Set `$InputHash` and `$BuildHash` from the trusted capture and build records. The following command runs without the large checkpoint. Use a Python environment with NumPy on the device host.

```powershell
python -B .\src\python\frames.py .\models\input.npz .\models\scores.npz --capture-sha256 $InputHash --bridge .\build\proposal_bridge.dll --onnx .\models\head\proposer.onnx --dfp .\models\head\proposer.dfp --dfp-sha256 $BuildHash
```

Retain the device host's output separately. Verify the completed count and the input and DFP digests. Bring back the score archive and set `$ScoreHash` from the printed `recording` digest. On the GPU machine run

```powershell
& $GpuPython -B .\src\python\run.py $Checkpoint .\models\head .\models\replay.json --backend replay --recording .\models\scores.npz --recording-sha256 $ScoreHash
```

Compare `context.replay.source` and `context.replay.dfp` with your trusted input and build digests. The reader checks the model contract, all FP32 scores against the reference, and the full prefix digest and feature bytes in order. It stops on unused scores or a changed proposal trajectory. A recording alone cannot prove device provenance. Replay measures token decisions. Its timing omits the device and transfer.

## How proposals are verified

1. After greedy prefill the host has a committed token and the normalized target state that produced it. A fixed signed fold compresses the 2,560-dimensional state to 576 values. The last three committed token IDs each supply 64 deterministic signs. Host FP32 input and output are 3,072 bytes each. Those sizes describe the API boundary, not PCIe traffic.
2. The MX3 graph uses three affine maps and two ReLUs. The measured DFP uses default eight-bit weights, BF16 input packing and GBFloat80 output packing. IDs 0–253 in each classifier index a training-only shortlist. Class 254 requests the corresponding token from the longest previous suffix match. Class 255 or an unavailable copy ends the proposal. These classes are local indices, never tokenizer IDs.
3. This benchmark uses depth two. The first class decision must agree with the embedded MTP first prediction. If it does, a second suggestion may replace a recursive MTP call. Otherwise the normal MTP path fills the remaining budget. The third classifier is trained and measured for agreement but unused in depth-two decoding.
4. The target advances its recurrent and attention state along confirmed IDs only. A mismatch commits the correction from the target and discards the unverified suffix. A fully accepted draft earns a target bonus if there is room. Every output token still requires a target call. This intentionally conservative implementation establishes token identity. It cannot demonstrate savings from batched target verification.

## Measurements and limitations

The [compact measurements](assets/observations.json) separate three experiments. Timing covers tokenized prompt IDs through final GPU synchronization. Load, calibration, chat rendering and detokenization are excluded. One distinct first-use question precedes six held-out prompts. Mode order rotates by prompt. Each mode produced the same 140 warm IDs at a 24-token cap and chat stop ID 248046.

| Standalone example, CPU proposals and GPU verification | Tokens/s | MTP calls | Draft IDs accepted / offered |
|---|---:|---:|---:|
| Direct target | 10.09 | 0 | — |
| Embedded MTP | 8.88 | 105 | 81 / 105 |
| Suffix copy plus MTP | 9.52 | 99 | 80 / 106 |
| Learned head plus MTP with capture | 9.24 | 98 | 79 / 106 |

An existing C++ shared-mode host executed the compiled DFP on a physical four-chip module. It used 63 recorded causal feature rows, including 10 first-use rows, with identical MobileNet controls before and after. The SDK completed 65 requests with no fallback. The device and FP32 reference agreed on 187 of 189 top classes, including every first-horizon ranking. Median native send-to-receive latency was 1.00 ms. The 95th percentile was 124.96 ms. The independent file-based host added considerable overhead.

A fresh GPU replay consumed each physical result only after verifying the same prefix and feature bytes. It accepted **4 of 8** forwarded learned positions. Those IDs were two newlines, a space plus a quotation mark and a space. The other 75 accepted draft IDs came from MTP. This is limited evidence about formatting. Target-only decoding was fastest in the table.

A second teacher capture reproduced the 5,841 states, trained weights, ONNX and calibration tensors byte for byte. The recompiled 431,665-byte hardware section matched the device-tested build. The complete containers differed in metadata and simulator data. The two-machine capture command reproduced all 63 feature rows. The replay command consumed the prior hardware results once each, with identical draft and correction decisions in a new GPU process. Reusing those results provides a reproducibility check on the same examples.

The short standalone C++ bridge here was compiled and loaded separately. The prior device run used the same SDK send and receive API through an existing host. Device throughput for this new bridge remains unmeasured. Replay timing excludes device execution. The example makes no claim of faster generation, universal token transfer, stochastic equivalence or deployment in a serving runtime.

## Third-Party Licenses

* The original example code and prompts are [MIT licensed](LICENSE.md). Copyright 2026 Forgekeeper Studios / grtninja.
* [Qwen3.5-4B and tokenizer](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE), [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE), [tokenizers](https://github.com/huggingface/tokenizers/blob/main/LICENSE), [safetensors](https://github.com/safetensors/safetensors/blob/main/LICENSE) and [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) use Apache-2.0.
* [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) and [psutil](https://github.com/giampaolo/psutil/blob/master/LICENSE) use BSD-style licenses. [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) uses MIT.
* [MxAccl](https://github.com/memryx/MxAccl/blob/release/LICENSE-MPL-2.0) uses MPL-2.0. The separately installed compiler, Windows driver and firmware are subject to the [MemryX software terms](https://developer.memryx.com/license.html). This example distributes no model weights, DFPs, drivers or runtime binaries.
