# Visual Speech AI

**End-to-end visual speech recognition — converting silent video into English text using deep learning.**

[Live Demo](https://visual-speech-ai-394082282251.asia-south1.run.app) · [API Documentation](https://visual-speech-ai-394082282251.asia-south1.run.app/docs) · [Docker Hub](https://hub.docker.com/r/piyusshh13/visual-speech-ai)

![Python](https://img.shields.io/badge/Python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688) ![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED) ![Cloud Run](https://img.shields.io/badge/Google%20Cloud-Cloud%20Run-4285F4)

> Research and portfolio prototype. Recognition is imperfect, and live demo availability depends on cloud resources. Initial requests may experience a cold start.

## 1. What problem does this project solve?

Conventional automatic speech recognition (ASR) depends on an audio signal. When audio is missing, muted, corrupted or unusable, an audio-only transcription system cannot reliably recover what a person said.

Visual Speech AI explores an alternative: **predict spoken English from the temporal movement of a person's lips and surrounding mouth region, without supplying audio to the recognition model.**

Potential applications include accessibility research, silent-video transcription and visual speech as a complementary signal for future multimodal systems. This prototype does not claim to provide reliable accessibility or high-stakes transcription services.

The engineering problem extends beyond recognition itself. A large research model must be connected to raw video inputs, robust preprocessing, constrained computing resources, an inference API and a usable interface. The objective was to build that complete pipeline while measuring and reducing its computational cost.

## 2. Application demo

![Application demo](docs/images/Running_Application.png)

Users can record a short webcam clip or upload an existing video, generate a visual-only transcript, optionally refine the text using an LLM, and inspect detailed inference timings. The original prediction is always preserved for comparison.

**Input:** Single-speaker English video, up to 5 seconds and 50 MB.

**Output:** Predicted transcript, optional refined transcript and stage-level performance metrics.

## 3. System architecture

```mermaid
flowchart TD
    A[Webcam or uploaded video] --> B[FastAPI validation]
    B --> C[FFmpeg decoding at 25 FPS]
    C --> D[Scaled sparse facial landmark detection]
    D --> E[Landmark interpolation and face alignment]
    E --> F[Mouth ROI cropping and tensor transformation]
    F --> G[Pretrained Auto-AVSR visual model]
    G --> H[Original transcript]
    H --> I[Browser interface]
    H --> J[Optional Groq text refinement]
    J --> I
    C -. Processing metrics .-> K[Performance dashboard]
    D -. Processing metrics .-> K
    G -. Inference metrics .-> K
    K --> I
```

### Recognition model

The application integrates the pretrained Auto-AVSR visual speech recognition model, with approximately 250 million parameters. Its visual frontend combines spatiotemporal convolution and residual feature extraction, followed by a Conformer encoder and hybrid CTC/attention decoding. SentencePiece tokens are decoded into text.

The model was not trained from scratch. The final application uses the original pretrained checkpoint; the optimization work changes preprocessing and serving rather than learned model weights.

### Video preprocessing

1. Decode the video with FFmpeg, exclude audio and normalize the frame rate to 25 FPS.
2. Detect faces and facial landmarks using RetinaFace and FAN.
3. Estimate landmarks on selected, reduced-resolution frames and map coordinates back to the original resolution.
4. Interpolate missing landmarks, align the face and extract a 96 × 96 mouth region.
5. Convert the mouth sequence to grayscale, center-crop to 88 × 88 and normalize it for the model.
6. Run visual-only inference on the complete temporal sequence.

The final model input has shape `(T, 1, 88, 88)`, where `T` is the number of video frames.

## 4. Engineering challenges and solutions

| Challenge | Engineering decision | Outcome / trade-off |
|---|---|---|
| Poor recognition on personal recordings | Compared labeled LRS3 clips with webcam and phone recordings; inspected facial landmarks and mouth crops | Identified recording quality and domain mismatch as plausible contributors. Reliable recognition across arbitrary videos remains unresolved. |
| Expensive video decoding | Replaced intermediate video re-encoding with FFmpeg raw-frame streaming into memory | Reduced unnecessary disk and encoding work; decoded frames still consume RAM. |
| Repeated facial landmark detection | Reduced detection resolution and evaluated sparse landmark strides | Fewer detector calls while retaining every frame for recognition; interpolation can miss rapid motion. |
| CPU inference constraints | Profiled individual stages and selected separate CPU/GPU preprocessing settings | Improved observed latency without retraining; CPU inference remains slower than real time. |
| Large model and memory pressure | Load models once per server process, limit clip size and duration, serialize recognition requests and clean up temporary uploads | Avoid repeated model initialization and overlapping heavy inference; concurrent recognition throughput is limited. |
| Dependency compatibility | Replaced unavailable video-loading APIs with FFmpeg/OpenCV and resolved third-party package imports in Docker | Enabled the pipeline to run in a containerized Linux environment. |
| Backend startup delays | Added health/configuration endpoints and frontend connection polling | The loaded frontend can recover when the API becomes ready; the first page load still depends on server startup. |
| Cloud deployment failures | Addressed checkpoint availability, container memory limits and port configuration | Deployed a CPU-based application on Google Cloud Run; resource availability and cold starts remain constraints. |
| Incorrect or awkward transcripts | Added optional text-only LLM refinement with structured output and preserved the raw prediction | Can improve readability, but cannot recover missing visual evidence and may change meaning. |

### Why not simply fine-tune the model?

Partial fine-tuning feasibility was explored, including parameter freezing and gradient checks. However, the proposed training dataset's original split provenance and usage permissions could not be adequately verified. Fine-tuning was therefore not completed. The final application retains the original pretrained weights rather than claiming an unsupported accuracy improvement.

## 5. Model evaluation

Initial feasibility evaluation on a subset of 50 LRS3 samples:

| Metric | Observed result |
|---|---:|
| Corpus word error rate (WER) | 28.21% |
| Corpus character error rate (CER) | 19.60% |
| Exact matches | 23 / 50 |
| Exact match rate | 46.00% |
| Mean model inference latency (baseline experiment) | 0.8239 s |

WER measures word substitutions, deletions and insertions relative to reference word count. CER applies the same principle to characters.

These are small-subset feasibility results, not full LRS3 benchmark results, cloud latency measurements or proof of generalization to webcam recordings.

## 6. Performance optimization experiments

The pipeline was profiled before optimization to identify actual bottlenecks instead of assuming the neural network was the only expensive component.

### GPU preprocessing experiment

On nine development phone recordings, the original preprocessing pipeline was compared with reduced-resolution, sparse landmark detection using the same pretrained recognition weights.

| Metric | Original | Optimized (scale 0.5, stride 3) |
|---|---:|---:|
| Median processing latency | 8.67 s | 2.34 s |
| Corpus WER | 64.44% | 51.11% |
| Corpus CER | 41.85% | 25.99% |

**Observed median speedup: 3.70× (72.97% latency reduction).**

These nine clips were used during optimization, so the WER change is a development-set observation, not an independent accuracy improvement. Results do not establish equivalent speedup on Cloud Run or other hardware.

### Device-specific configurations

| Setting | CPU | GPU |
|---|---:|---:|
| Detection scale | 0.25 | 0.50 |
| Landmark stride | 5 | 3 |
| Target FPS | 25 | 25 |

Detection scale applies to landmark estimation, not the final mouth pixels. Landmark stride reduces detector calls, not the number of frames passed to the recognition model. CPU settings were selected after comparing latency and recognition errors on small development samples.

## 7. Deployed application performance

![Inference metrics](docs/images/Inference.png)

The following values are from one observed CPU application request shown in the screenshot, not a load test or average latency benchmark.

| Metric | Observed value |
|---|---:|
| Video duration | 4.92 s |
| Frames | 123 |
| Detection calls | 26 |
| Preprocessing | 15.95 s |
| Model inference | 24.49 s |
| Total processing | 40.44 s |
| Browser elapsed time | 41.07 s |
| Real-time factor | 8.22× |
| Optional LLM refinement | 1.09 s |

![Processing stages](docs/images/Preprocessing_pipeline.png)

| Stage | Time |
|---|---:|
| Video loading | 1.82 s |
| Landmark detection | 13.73 s |
| Mouth cropping | 0.38 s |
| Tensor transformation | 0.03 s |
| Model inference | 24.49 s |

Landmark detection and model inference account for approximately 94.5% of total processing in this example. Sparse detection required 26 calls for 123 frames, approximately 79% fewer calls than per-frame detection. This is a call-count reduction, not a claim of equivalent latency reduction.

An RTF of 8.22 means processing takes 8.22 times the video duration. The application supports recorded-clip recognition, **not real-time streaming lip reading**. The screenshot does not establish transcription accuracy because a verified reference transcript is not provided.

## 8. Optional LLM refinement

Groq's `openai/gpt-oss-20b` receives only the predicted transcript text, not the video. Refinement is a separate, user-triggered operation. The interface displays both outputs and warns that refinement can introduce errors.

This stage is not a second visual recognition model and is not proven to improve WER on independent data.

## 9. Technology stack

| Layer | Technologies |
|---|---|
| Deep learning | PyTorch, pretrained Auto-AVSR, Conformer, CTC/attention |
| Computer vision | RetinaFace, FAN, OpenCV, NumPy |
| Video processing | FFmpeg |
| Evaluation | WER, CER, exact match, stage-level latency, real-time factor |
| Backend | Python, FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Optional refinement | Groq, GPT-OSS 20B |
| Deployment | Docker, Docker Hub, Google Cloud Run |
| Version control | Git, GitHub, pinned Git submodules |

## 10. API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Browser application |
| GET | `/health` | Model and API readiness |
| GET | `/config` | Device, preprocessing settings and input limits |
| POST | `/predict` | Multipart video upload and visual speech inference |
| POST | `/refine` | Optional text refinement |
| GET | `/docs` | Interactive Swagger documentation |

## 11. Repository structure

```text
visual-speech-ai/
├── auto_avsr/              # Third-party submodule
├── face_detection/         # Third-party submodule
├── face_alignment/         # Third-party submodule
├── backend/                # API, preprocessing, inference and evaluation
├── frontend/               # Browser interface
├── notebook/               # Feasibility and optimization experiments
├── docs/images/            # Application screenshots
├── checkpoints/            # Local model weights (excluded from Git)
├── cpu_evaluation.csv
├── Dockerfile
├── requirements.txt
├── start_app.ps1
└── README.md
```

## 12. Run locally with Docker

```bash
git clone --recurse-submodules https://github.com/Piyusshh13/visual-speech-ai.git
cd visual-speech-ai
git lfs install
git -C face_detection lfs pull
git -C face_alignment lfs pull
```

For an existing clone, run `git submodule update --init --recursive`.

Obtain the compatible pretrained checkpoint from the [Auto-AVSR upstream project](https://github.com/mpc001/auto_avsr), subject to its applicable terms, and place it at:

```text
checkpoints/vsr_trlrs2lrs3vox2avsp_base.pth
```

Build and run the CPU container from the repository root:

```bash
docker build -t visual-speech-ai:local .
docker run --rm --name visual-speech-ai -p 127.0.0.1:8000:8000 --mount "type=bind,source=$(pwd)/checkpoints,target=/app/checkpoints,readonly" visual-speech-ai:local
```

The mount command above is for Bash. In PowerShell, replace `$(pwd)` with `$((Get-Location).Path)`.

For optional refinement, create a local `.env` containing `GROQ_API_KEY` and optionally `GROQ_MODEL=openai/gpt-oss-20b`, then add `--env-file .env` before the image name in the run command. Never commit credentials or bake them into an image.

Wait for `Application startup complete` in the container logs before opening:

- Application: http://localhost:8000
- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

Published image: `piyusshh13/visual-speech-ai:v1.0.1`. See Docker Hub for available tags and checkpoint requirements.

## 13. Limitations and future work

- Visual ambiguity: different sounds can produce similar visible mouth movements.
- Recognition quality varies with lighting, pose, mouth visibility, resolution and speaker characteristics.
- The current interface supports English clips of up to five seconds and 50 MB.
- CPU inference is slower than real time; GPU serving and model compression could be investigated.
- Larger independent evaluation sets and controlled load testing are needed.
- Public serving would benefit from stronger resource limits, abuse prevention and monitoring.
- This prototype is not intended for surveillance or high-stakes transcription.

## 14. Original contributions and attribution

My contributions focus on end-to-end ML engineering: feasibility evaluation, video preprocessing optimization, latency profiling, device-specific configuration, inference serving, frontend integration, optional LLM refinement, Docker packaging and cloud deployment.

The recognition model and facial detection/alignment implementations originate from existing research and open-source projects:

- [Auto-AVSR](https://github.com/mpc001/auto_avsr)
- [Face Detection](https://github.com/hhj1897/face_detection)
- [Face Alignment](https://github.com/hhj1897/face_alignment)

Consult upstream licenses and checkpoint terms before reuse or redistribution. Weight redistribution permissions require separate verification.

## Author

**Piyush Parmar** · [GitHub](https://github.com/Piyusshh13)
