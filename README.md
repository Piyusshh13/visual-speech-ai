# Visual Speech AI

**Visual-only speech recognition: turn silent video into English text.**

An end-to-end ML engineering application integrating a pretrained Auto-AVSR model, CPU-oriented video preprocessing, FastAPI, a browser interface, optional LLM transcript refinement and containerized cloud deployment.

[Live demo](https://visual-speech-ai-394082282251.asia-south1.run.app) · [API documentation](https://visual-speech-ai-394082282251.asia-south1.run.app/docs) · [Docker Hub](https://hub.docker.com/r/piyusshh13/visual-speech-ai)

> Research and portfolio prototype. Predictions may be incorrect. The live demo depends on cloud resource availability.

## Application demo

Record a short clip using the webcam or upload a video. Generate a visual-only transcript and optionally refine its wording using an LLM. The interface preserves the original prediction for comparison.

![Application interface and transcript comparison](docs/images/application-demo.png)

## Problem statement

Conventional automatic speech recognition relies on audio. Visual speech recognition instead estimates spoken words from mouth movements, making it useful for exploring transcription when audio is unavailable. Visual ambiguity, lighting, pose and recording quality make this a challenging problem.

## System architecture

```mermaid
flowchart TD
    A[Webcam or uploaded video] --> B[FastAPI backend]
    B --> C[Video loading]
    C --> D[Face and landmark detection]
    D --> E[Face alignment and mouth cropping]
    E --> F[Tensor transformation]
    F --> G[Pretrained Auto-AVSR visual model]
    G --> H[Original transcript]
    H --> I[Browser interface]
    H --> J[Optional Groq LLM refinement]
    J --> I
    C -. Stage timings .-> K[Performance dashboard]
    G -. Inference timing .-> K
    K --> I
```

The recognition model uses visual input rather than audio. The optional refinement stage sends transcript text, not video, to Groq. It is not an independent lip-reading model and may introduce semantic errors.

## Technology stack

| Layer | Technology |
|---|---|
| Visual speech recognition | Pretrained Auto-AVSR, PyTorch |
| Video preprocessing | FFmpeg, face detection, facial landmarks, mouth ROI |
| Backend | Python, FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Optional text refinement | Groq, `openai/gpt-oss-20b` |
| Deployment | Docker, Docker Hub, Google Cloud Run |
| Version control | Git, GitHub, pinned Git submodules |

## Model evaluation

Initial feasibility evaluation on 50 LRS3 samples using the pretrained model:

| Metric | Observed result |
|---|---:|
| Corpus word error rate (WER) | 28.21% |
| Corpus character error rate (CER) | 19.60% |
| Exact matches | 23 / 50 |
| Exact match rate | 46.00% |
| Average model inference latency in baseline experiment | 0.8239 s |

These are small-sample baseline results, not full LRS3 benchmark results or Cloud Run performance measurements. They do not establish accuracy on arbitrary webcam recordings or improvements from LLM refinement. See the feasibility notebook and CPU evaluation files for project experiments.

## CPU optimization and inference profiling

The deployed application exposes preprocessing and model inference timings separately. Detection is performed at reduced image scale and at a configured landmark stride to reduce repeated detection work.

![CPU inference performance dashboard](docs/images/inference-performance.png)

### Example Cloud Run request

| Metric | Observed value |
|---|---:|
| Video duration | 4.00 s |
| Frames | 100 |
| Device | CPU |
| Detection scale | 0.25 |
| Landmark stride | 5 |
| Detection calls | 21 |
| Preprocessing | 16.59 s |
| Model inference | 12.84 s |
| Total processing | 29.43 s |
| Browser elapsed time | 34.32 s |
| Real-time factor | 7.36× |
| Optional LLM refinement | 0.94 s |

![Stage-level latency breakdown](docs/images/processing-stages.png)

| Processing stage | Time |
|---|---:|
| Video loading | 3.06 s |
| Landmark detection | 13.21 s |
| Mouth cropping | 0.31 s |
| Tensor transformation | 0.01 s |
| Model inference | 12.84 s |

Landmark detection and model inference account for approximately 88.5% of processing time in this example. They are the main targets for further optimization. The real-time factor is processing time divided by video duration; 7.36× means processing takes substantially longer than playback. This is **not real-time streaming recognition**.

These figures describe one observed request, not average or percentile latency. No speedup claim is made without a controlled before/after benchmark.

## Repository structure

```text
visual-speech-ai/
├── auto_avsr/              # Third-party submodule
├── face_detection/         # Third-party submodule
├── face_alignment/         # Third-party submodule
├── backend/                # API, preprocessing, inference, evaluation
├── frontend/               # Browser interface
├── notebook/               # Feasibility experiment
├── docs/images/            # Application screenshots
├── cpu_evaluation.csv
├── Dockerfile
├── requirements.txt
├── start_app.ps1
└── README.md
```

## Run locally with Docker

Clone the repository with its pinned dependencies:

```bash
git clone --recurse-submodules https://github.com/Piyusshh13/visual-speech-ai.git
cd visual-speech-ai
```

If already cloned, initialize the dependencies with `git submodule update --init --recursive`.

Obtain the compatible pretrained checkpoint from the [Auto-AVSR upstream project](https://github.com/mpc001/auto_avsr), subject to its applicable terms, and place it at:

```text
checkpoints/vsr_trlrs2lrs3vox2avsp_base.pth
```

Model weights are intentionally excluded from Git. Build and start the CPU container:

```bash
docker build -t visual-speech-ai:local .
docker run --rm -p 8000:8000 visual-speech-ai:local
```

Open http://localhost:8000 and http://localhost:8000/docs. For optional LLM refinement, configure the Groq credential according to the backend configuration and inject it at runtime (for example, using Docker's `--env-file .env` option). Never commit credentials or bake them into the image.

## Cloud deployment

The application is packaged as a Docker image and deployed on Google Cloud Run using CPU inference. Deployment work included resolving missing checkpoint files, memory-limit failures and container port configuration. The published container version is `v1.0.1`.

## Limitations and future work

- English visual-only recognition; the current interface limits clips to five seconds and 50 MB.
- Lip movements alone can be ambiguous; prediction accuracy varies with recording conditions.
- CPU processing is slower than real time in the observed cloud request.
- LLM refinement can alter meaning and is not proven to improve WER.
- Larger evaluation sets, controlled optimization experiments, load testing and GPU acceleration are potential next steps.
- This prototype is not intended for high-stakes transcription or surveillance.

## Attribution

This project integrates existing pretrained models and third-party implementations. The original contributions are application integration, preprocessing configuration, evaluation, performance instrumentation, API, frontend and deployment work; the recognition model was not trained from scratch.

- [Auto-AVSR](https://github.com/mpc001/auto_avsr)
- [Face Detection](https://github.com/hhj1897/face_detection)
- [Face Alignment](https://github.com/hhj1897/face_alignment)

Consult upstream licenses and checkpoint terms before reuse or redistribution. Third-party licensing and weight redistribution permissions require separate verification.

## Author

**Piyush Parmar** · [GitHub](https://github.com/Piyusshh13)
