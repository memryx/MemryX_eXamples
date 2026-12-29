# Mediapipe Hand Landmarks

This applications uses Mediapipe Palm and Hand models ('full' variants) to detect hands and draw keypoints on them in real time. This guide provides setup instructions, model details, and code snippets to help you quickly get started.

<p align="center">
  <img src="assets/hand.gif" alt="Mediapipe Hand Landmarks" width="25%" />
</p>

## Overview

| **Property**         | **Details**                                                                                  
|----------------------|------------------------------------------
| **Model**            | [MediaPipe Palm detection model](https://mediapipe.readthedocs.io/en/latest/solutions/hands.html#palm-detection-model)🔗, [MediaPipe Hand Landmark model](https://mediapipe.readthedocs.io/en/latest/solutions/hands.html#hand-landmark-model)🔗
| **Model Type**       | Palm Detection & Hand Landmark Models
| **Framework**        | TFLite
| **Model Source**     | [Palm Detection (Full)](https://storage.googleapis.com/mediapipe-assets/palm_detection_full.tflite)🔗⬇️ ,  [Hand Landmark (Full)](https://storage.googleapis.com/mediapipe-assets/hand_landmark_full.tflite)🔗⬇️ from the [google-edge-ai/mediapipe repository](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/models.md#hands)🔗
| **Pre-compiled DFP** | [Download here](https://developer.memryx.com/example_files/2p2/mediapipe_hands.zip)
| **Input**            | Input size for Palm Detection Model: (192,192,3), Input size for Hand Landmark model : (224,224,3)
| **Output**           | Output from HandLandmark model: bounding boxes, landmarks, rotated landmarks, handedness, confidence 
| **License**          | [MIT License](LICENSE.md)


## Requirements

### Linux

Before running the application, ensure that **OpenCV** is installed

You can install OpenCV using the following command:

```bash
pip install opencv-python==4.11.0.86
```

### Windows

On Windows, first make sure you have installed [Python 3.11](https://apps.microsoft.com/detail/9nrwmjp3717k)🔗

Then open the `src/python_windows/` folder and double-click on `setup_env.bat`. The script will install all requirements automatically.


## Running the Application (Linux)

### Step 1: Download or Compile DFP

#### Linux

To download and unzip the precompiled DFPs, use the following commands:

```bash
mkdir models && cd models
wget https://developer.memryx.com/example_files/2p2/mediapipe_hands.zip
unzip mediapipe_hands.zip
```

<details>
<summary> (Optional) Download and Compile the Model Yourself </summary>

If you prefer, you can download and compile the model rather than using the precompiled model. Download the pre-trained 

* Palm Detection and HandLandmark models from from the [google-edge-ai/mediapipe repository](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/models.md#hands)🔗

```bash
wget https://storage.googleapis.com/mediapipe-assets/palm_detection_full.tflite
wget https://storage.googleapis.com/mediapipe-assets/hand_landmark_full.tflite
```

You can now use the MemryX Neural Compiler to compile the model and generate the DFP file required by the accelerator:

```bash
mx_nc -m hand_landmark_full.tflite palm_detection_full.tflite --autocrop
```

**NOTE:** if you compile the DFP yourself, the NeuralCompiler will create a cropped post-processing model. This model is just simple data organziation operations, so our `MxHandPose.py` actually forgoes use of the `post.tflite` and uses plain numpy functions. Thus it is safe to delete the post model file.

</details>


#### Windows

[Download](https://developer.memryx.com/example_files/2p2/mediapipe_hands.zip) and open the zip, and place the .dfp file in the `models/` folder.

---

Your folder structure should now be:
```
|- README.md
|- LICENSE.md
|- models/
|  |- models.dfp
|
|- src/
|  |- python/
|      |- mp_handpose.py
|      |- mp_palmdet.py
|      |- MxHandPose.py
|      |- run.py
|  |- python_windows/
|      |- lib/ 
|      |- mp_handpose.py
|      |- mp_palmdet.py
|      |- MxHandPose.py
|      |- run.py
```



### Step 2: Run the Program

#### Linux

To run on Linux, make sure your python env is activate and simply execute the following commands:

```bash
python src/python/run.py
```

Hit 'q' to quit the program!

#### Windows

On Windows, you can just **double-click the `run_windows.bat` file** instead of invoking the python interpreter on the command line.


## Third-Party Licenses

*This project utilizes third-party software and libraries. The licenses for these dependencies are outlined below:*

- **Models**: [MediaPipe Palm detection model and MediaPipe Hand Landmark model from google-ai-edge/mediapipe repository](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/models.md#hands)🔗
    - License : [Apache 2.0 License](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) 🔗
- **Code Reuse**: Preprocessing and postprocessing code was used from the [opencv repository](https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe)🔗
    - License : [Apache 2.0 License](https://github.com/opencv/opencv_zoo/blob/main/models/handpose_estimation_mediapipe/LICENSE)🔗

## Optional: externally routed native hand ROI inference (PAIR)

An experimental complementary integration in [NVIDIA Personal AI Router PR #312](https://github.com/NVIDIA/Personal-AI-Router/pull/312), exact revision [10ca2680f78b](https://github.com/grtninja/Personal-AI-Router/tree/10ca2680f78bc275fec6543fed2b6ce7637e090e/services/nvpair-memryx-adapter), demonstrates routing an independent, typed hand-landmark request to an operator-provisioned native MX3 service. PAIR selects the request owner; the native service owns the DFP, PCIe device and inference. This is not distributed model execution, a chat model, or a replacement for the existing camera and palm detection pipeline.

### Requirements and model contract

- A compatible MemryX SDK and **already qualified** native hand DFP service; use the [Windows SDK 2.1 guide](https://developer.memryx.com/2p1/get_started/install_windows.html) for the tested Windows runtime. The upstream example's SDK 2.2 download is not automatically an identical DFP.
- Review the draft PAIR integration and its [adapter instructions](https://github.com/grtninja/Personal-AI-Router/blob/10ca2680f78bc275fec6543fed2b6ce7637e090e/services/nvpair-memryx-adapter/README.md). The external service is not included in PAIR or this example; no installer, private registry, driver, DFP, images or tensor data are shipped here.
- Python 3.9+ standard library for the optional offline checker; the native service implementation may be C++. This Python utility is not a Windows Python accelerator runtime.

| Field | Qualified native hand ROI contract |
|---|---|
| PAIR model | `mx3:Handpose_estimation_mediapipe_224_224_3_onnx` |
| Workload / task | `native-tensor` / `hand_landmarks` |
| Request input | Operator-cropped, aligned RGB ROI, 224 × 224 × 3, integer RGB8 0–255; flattened or HWC nested |
| Native input metadata | MXA shape [224, 224, 1, 3], float32 raw storage; preprocessing owned by the admitted native service |
| Output ports | 0: 1, 1: 1, 2: 63, 3: 63 elements, total 128; finite outputs with per-port SHA-256 |
| Consumer output | 21 normalized ROI landmarks when a hand is present; no full-frame or world projection claim |
| Delivery / fallback | One typed request; do not silently replay an uncertain physical execution or use CPU inference |

### Repeat the contract check

1. Independently qualify the native DFP with a known operator-owned hand ROI. Confirm model hash, exact input layout, ready status, supported outputs and actual completed inference; enumeration alone is insufficient. Make sure no other client is submitting jobs during the isolated check.
2. Bring up the isolated PAIR adapter and proxy as described in the linked draft. Check its `GET /health` and `GET /v1/models`: the service must advertise the selected typed model ready, with fallback disabled and the correct shape/encoding.
3. Submit a single `POST /v1/mx3/infer` with JSON fields `model` and `input` to the explicitly configured loopback proxy. Preserve the **raw response** in a private local JSON file; it contains output samples and ownership metadata. Do not publish it. If the request times out, record failure and resolve ownership before attempting a new job.
4. From the same native service, independently retrieve the receipt for the response's `receipt_id` using its documented receipt-readback endpoint (the PAIR draft's shared registry contract uses `GET <configured-registry-prefix>/receipts/<receipt-id>`). Save that raw receipt separately; an envelope containing a `receipt` object is accepted. Do not fabricate a second record by copying the proxy output.
5. Run the offline comparison:

```sh
python -B src/python_pair/verify_receipt.py --response response.json --native-receipt native-receipt.json
```

A successful comparison checks matching job/receipt identity, ownership and DFP hash, finite samples and matching output port digests, increasing reported completion count, no CPU fallback, and the scoped 21-point result. It prints only a small summary. This is receipt contract consistency, not independent hardware attestation, full tensor hash recomputation or model accuracy validation. The PAIR draft also provides its own proxy lifecycle verifier; run it separately for the orchestration result. Source-only tests for this supplemental checker:

```sh
python -B -m unittest discover -s src/python_pair -v
```

### Reported hardware result and limitations

The linked PAIR PR reports two real local Windows MX3 routing runs with an operator-cropped hand ROI: 21 landmarks, four output ports, 128 finite values, no CPU fallback, and output digests matched to a separate native receipt readback. Completion counts advanced 21→22 and, in a newly qualified registry generation, 1→2; final native latency was 1114.75 ms. The final proxy delivered the result and released its listeners but exited 1 during teardown, so successful inference is **not** a clean full-lifecycle pass.

A second Windows host with matching SDK/driver binaries did not complete official shared or exclusive local benchmarks by the deadline, even after verified manager recovery. The displayed FPS remained zero, but an independent callback count was not obtained; the native registry separately recorded zero completed requests. It was not qualified for PAIR routing. Do not treat this as cross-host inference, peer discovery, cluster TLS validation, a throughput improvement or production readiness. The supplemental checker was also run against two previously persisted genuine response/readback pairs from the development work linked in PR #312: direct adapter (1706.19 ms native) and earlier isolated PAIR route (4025.41 ms native). Both passed identity, counter, output digest/sample, 128-value, 21-landmark and no-fallback checks. The final later run above retains a consolidated proof and native receipt, but not its raw PAIR response, so it was not rechecked as a raw pair. No hardware results are bundled with the checker; its unit tests use explicitly synthetic contract fixtures.

### Third-party licenses

The supplemental checker is MIT-licensed under this example's [license](LICENSE.md), with Forgekeeper Studios attribution. It uses Python's standard library only. NVIDIA PAIR and its separately linked contribution are Apache-2.0 licensed ([license](https://github.com/NVIDIA/Personal-AI-Router/blob/develop/LICENSE)). The existing MediaPipe example and model sources retain their existing licenses; this supplement neither redistributes models nor asserts that the qualified ONNX DFP is identical to the linked precompiled TFLite-based example.
