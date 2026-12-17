import argparse
import sys
import torch

from backend.config import (
    AUTO_AVSR_DIR,
    CHECKPOINT_PATH
)


def load_model():

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not AUTO_AVSR_DIR.is_dir():
        raise FileNotFoundError(
            f"Repository not found: {AUTO_AVSR_DIR}"
        )

    # Make Auto-AVSR modules importable
    sys.path.insert(0, str(AUTO_AVSR_DIR))

    from lightning import ModelModule
    from datamodule.transforms import VideoTransform

    from preparation.detectors.retinaface.detector import (
        LandmarksDetector
    )

    from preparation.detectors.retinaface.video_process import (
        VideoProcess
    )

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    print(f"Loading models on {device}")

    # Initialize visual-only model
    args = argparse.Namespace()
    args.modality = "video"

    modelmodule = ModelModule(args)

    # Load original pretrained weights
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    modelmodule.model.load_state_dict(
        checkpoint,
        strict=True
    )

    del checkpoint

    modelmodule = modelmodule.to(device)
    modelmodule.eval()

    # Initialize landmark detector
    landmarks_detector = LandmarksDetector(
        device=str(device),
        model_name="resnet50"
    )

    # Initialize mouth processing
    video_processor = VideoProcess(
        convert_gray=False
    )

    video_transform = VideoTransform(
        subset="test"
    )

    print("All models loaded successfully")

    return {
        "modelmodule": modelmodule,
        "landmarks_detector": landmarks_detector,
        "video_processor": video_processor,
        "video_transform": video_transform,
        "device": device
    }