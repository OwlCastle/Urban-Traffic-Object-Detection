# Urban Traffic Object Detection

## Overview

This project investigates deep learning-based object detection in urban traffic scenes using YOLO26 and YOLO11 through the Ultralytics framework.

Four experimental configurations are evaluated to examine the effects of pretrained initialization, training image resolution, and detection model architecture.

The project also explores the ability of multimodal large language models (MLLMs) to perform object detection through structured JSON outputs without task-specific training.

The best-performing YOLO configuration achieves a validation mAP50–95 of 22.36%, compared with 17.26% for the baseline model trained from scratch.

## Dataset

The project uses a preprocessed subset of the D2-City dashcam dataset provided for a deep learning course.

| Split | Images | Annotated Bounding Boxes |
|---|---:|---:|
| Training | 10,000 | 82,410 |
| Validation | 1,000 | 8,608 |
| Test | 1,000 | Not available |
| Total | 12,000 | 91,018 |

Original image resolutions are 1920 × 1080 or 1280 × 720.

The dataset contains 12 object categories:

- Car
- Van
- Bus
- Truck
- Person
- Bicycle
- Motorcycle
- Open-tricycle
- Closed-tricycle
- Forklift
- Large-block
- Small-block

The dataset exhibits substantial class imbalance. Cars account for approximately 64.2% of training annotations, while forklifts have only 35 training annotations.

No forklift annotations are present in the validation set. Consequently, the reported macro-average AP is calculated across the 11 represented categories.

### Dataset Sources

- [D2-City Research Paper](https://arxiv.org/abs/1904.01975)
- [MS-COCO Dataset and Annotation Format](https://cocodataset.org/)

The exact course-provided dataset is a preprocessed subset of D2-City and is not included in this repository. Reproducing the reported results requires access to the same dataset split and annotations.

## Data Preprocessing

The original annotations follow the MS-COCO bounding box format:

```text
[x_min, y_min, width, height]
```

The preprocessing pipeline converts them into the normalized YOLO format:

```text
[class_id, x_center, y_center, width, height]
```

The conversion process includes:

- Bounding box coordinate transformation
- Coordinate normalization by image dimensions
- Category ID remapping from 1–12 to 0–11
- Bounding box clipping at image boundaries
- Consistent category mapping across dataset splits
- Automatic generation of the YOLO dataset configuration
- Annotation count verification and visualization

## Implementation

- YOLO26n training from random initialization
- Transfer learning using pretrained YOLO26n
- High-resolution object detection training
- Pretrained YOLO11n architecture comparison
- Automated COCO-to-YOLO annotation conversion
- Automatic mixed-precision training
- Best-checkpoint selection
- Standardized validation procedures
- Class-specific average precision analysis
- Precision-recall curve visualization
- Test image inference and bounding box visualization
- Multimodal LLM-based object detection
- Structured JSON parsing and visualization

## Experimental Setup

All four YOLO configurations use the same training dataset, validation split, random seed, and training budget.

| Parameter | Value |
|---|---|
| Epochs | 50 per configuration |
| Batch size | 32 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Final learning rate factor | 0.01 |
| Random seed | 42 |
| Training precision | Automatic Mixed Precision |
| Mosaic augmentation | Disabled during the final 10 epochs |
| Hardware | NVIDIA GeForce RTX 4090 |
| Platform | RunPod |
| Framework | Ultralytics |

### Experimental Configurations

| Group | Model | Initialization | Training Resolution |
|---|---|---|---:|
| A | YOLO26n | Random | 640 × 640 |
| B | YOLO26n | Pretrained | 640 × 640 |
| C | YOLO26n | Pretrained | 960 × 960 |
| D | YOLO11n | Pretrained | 640 × 640 |

Group A serves as the baseline.

Group B investigates transfer learning, Group C examines higher training resolution, and Group D compares an alternative pretrained detection model.

## Evaluation Metrics

The following metrics are used to evaluate detection performance:

- **mAP50:** Mean average precision at an IoU threshold of 0.50.
- **mAP50–95:** Mean average precision averaged across IoU thresholds from 0.50 to 0.95.
- **Precision:** Proportion of predicted detections that are correct.
- **Recall:** Proportion of ground-truth objects successfully detected.
- **Per-class AP:** Average precision for individual object categories.

The primary comparison metric is mAP50–95.

For a consistent comparison, the best checkpoint from each configuration is evaluated at the same input resolution of 640 × 640, regardless of its training resolution.

## Experimental Results

| Configuration | mAP50 | mAP50–95 | Precision | Recall | Training Time |
|---|---:|---:|---:|---:|---:|
| A: YOLO26n Scratch | 29.42% | 17.26% | 57.00% | 31.15% | 28.7 min |
| B: YOLO26n Pretrained | 36.10% | 21.72% | 46.86% | 38.77% | 29.0 min |
| C: YOLO26n Resolution 960 | **37.80%** | **22.36%** | 53.07% | 38.43% | 36.2 min |
| D: YOLO11n Pretrained | 36.36% | 22.22% | 51.66% | 37.06% | **21.2 min** |

All quantitative results are obtained from the validation dataset using the standardized evaluation resolution.

Training time includes training and validation but excludes dataset uploading and environment installation.

### Transfer Learning

Pretrained initialization provides the largest improvement among the evaluated modifications.

| Metric | Random Initialization | Pretrained |
|---|---:|---:|
| mAP50 | 29.42% | 36.10% |
| mAP50–95 | 17.26% | 21.72% |
| Recall | 31.15% | 38.77% |

Pretrained YOLO26n achieves an improvement of approximately 4.46 percentage points in mAP50–95 under the same training budget.

The increase in recall suggests that pretrained visual representations help the model detect more objects within the limited training duration, although precision decreases.

### Training Resolution

Increasing the training resolution from 640 to 960 improves mAP50–95 from 21.72% to 22.36% when both models are evaluated at resolution 640.

| Training Resolution | mAP50–95 | Training Time |
|---|---:|---:|
| 640 | 21.72% | 29.0 min |
| 960 | 22.36% | 36.2 min |

Higher-resolution training provides modest overall improvement at additional computational cost.

The improvement is more noticeable for certain categories, including closed-tricycles and small blocks.

During training, the 960-resolution configuration reaches approximately 27.83% validation mAP50–95 at its native evaluation resolution. This result is reported separately because it is not directly comparable with the standardized 640-resolution evaluation.

### Model Architecture

Pretrained YOLO11n achieves competitive detection performance with lower training time.

| Model | mAP50–95 | Training Time |
|---|---:|---:|
| YOLO26n | 21.72% | 29.0 min |
| YOLO11n | 22.22% | 21.2 min |

YOLO11n reduces training time by approximately 26.9% while achieving a slightly higher mAP50–95.

Because the models also differ in their pretrained weights and training objectives, the observed differences cannot be attributed exclusively to network architecture.

### Per-Class Performance

The following table reports AP50–95 for each represented validation category.

| Category | A | B | C | D |
|---|---:|---:|---:|---:|
| Car | 49.90% | 53.47% | 52.05% | 53.22% |
| Van | 26.05% | 26.51% | 25.29% | 27.06% |
| Bus | 28.59% | 37.01% | 37.19% | 38.59% |
| Truck | 29.40% | 35.25% | 35.34% | 36.15% |
| Person | 10.26% | 19.05% | 19.57% | 19.22% |
| Bicycle | 7.83% | 12.87% | 12.90% | 12.00% |
| Motorcycle | 6.49% | 7.76% | 8.59% | 8.40% |
| Open-tricycle | 18.25% | 22.42% | 22.66% | 23.21% |
| Closed-tricycle | 9.32% | 16.24% | 22.25% | 17.62% |
| Large-block | 3.66% | 8.08% | 8.05% | 7.61% |
| Small-block | 0.07% | 0.29% | 2.04% | 1.33% |

Cars consistently achieve higher AP than most other categories.

Small objects and underrepresented categories remain challenging. Class imbalance, object size, occlusion, and lighting conditions may contribute to these differences.

## Multimodal LLM-Based Object Detection

An additional experiment explores object detection using ChatGPT as a general-purpose multimodal large language model.

Unlike the YOLO configurations, this approach does not involve task-specific model training.

Five test images are selected using a fixed random seed. Each image is center-cropped and resized to 1024 × 1024.

The model receives the processed image, category definitions, coordinate conventions, and JSON output requirements.

The requested output format is:

```json
{
  "annotations": [
    {
      "category_id": 0,
      "bbox": [721, 199, 128, 86]
    }
  ]
}
```

Bounding boxes use absolute pixel coordinates in the format:

```text
[x_min, y_min, width, height]
```

The returned annotations are manually inserted into the notebook, parsed, and visualized.

### MLLM Results

| Image ID | Returned Bounding Boxes |
|---|---:|
| 11025 | 4 |
| 11114 | 4 |
| 11281 | 8 |
| 11654 | 8 |
| 11759 | 8 |
| Total | 32 |

The multimodal model successfully produces structured annotations that can be integrated into the visualization pipeline.

However, inaccurate localization, missed small objects, occlusion, and confusion between similar vehicle categories remain observable limitations.

Because ground-truth annotations are unavailable for the test images, this experiment is qualitative and does not report mAP.

## Visualization

The notebook includes visualizations for:

- Dataset annotations
- Training loss curves
- Validation mAP curves
- Precision-recall curves
- Confusion matrices
- Per-class average precision
- Comparative detection results
- Multimodal LLM-generated bounding boxes

The four YOLO models are evaluated qualitatively on the same eight test images using a confidence threshold of 0.25 and an input resolution of 640.

## Key Findings

- Transfer learning provides the largest observed improvement in detection performance.
- Higher training resolution improves detection performance at additional computational cost.
- YOLO11n achieves competitive accuracy with shorter training time.
- Small objects and underrepresented categories remain difficult to detect.
- Evaluation resolution must be controlled when comparing object detection models.
- Multimodal LLMs can generate structured detection outputs without task-specific training, but valid output structure does not guarantee accurate localization.

## Repository Structure

```text
Urban-Traffic-Object-Detection/
├── traffic_object_detection.ipynb
├── hw5_utils.py
├── requirements.txt
└── README.md
```

- `traffic_object_detection.ipynb`: Main experimental workflow, including training, evaluation, visualization, and multimodal detection.
- `hw5_utils.py`: Utility functions for dataset preparation, annotation conversion, training, evaluation, visualization, and result exporting.
- `requirements.txt`: Required Python dependencies.

Datasets and trained model weights are not included in this repository.

## Requirements

- Python 3
- PyTorch with CUDA support
- Ultralytics 8.4 or later, below version 9
- pandas
- Matplotlib
- Pillow
- PyYAML
- Jupyter Notebook
- CUDA-compatible GPU

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Obtain the course-compatible D2-City dataset archive.
2. Place the dataset archive at `/workspace/dataset.zip` or modify `DATA_ZIP` in the notebook.
3. Keep `hw5_utils.py` in the same directory as the notebook.
4. Launch a GPU-enabled Jupyter environment.
5. Configure the training parameters and output directory.
6. Run dataset preparation, training, evaluation, and visualization.

The original experiments were conducted on RunPod using an NVIDIA RTX 4090.

The notebook preserves recovery cells from the original execution. These cells are specific to the original training session and may need to be skipped or adapted when running the experiments in a new environment.

For the multimodal detection experiment, submit the processed images and generated prompt to a vision-capable language model, then insert the returned JSON annotations into the notebook.

## Generated Outputs

The experimental pipeline generates:

- Dataset configuration files
- Converted YOLO annotations
- Model checkpoints
- Training histories
- Validation metrics
- Per-class AP tables
- Precision-recall curves
- Confusion matrices
- Test image predictions
- MLLM prompts and JSON annotations
- Compressed experiment results

## Limitations

- Each configuration is evaluated using a single random seed.
- The same validation set is used for checkpoint selection and performance reporting.
- Test annotations are unavailable, preventing independent quantitative test evaluation.
- The dataset exhibits substantial class imbalance.
- Differences between pretrained architectures cannot be isolated from differences in pretrained weights.
- The 50-epoch training budget may not be sufficient for full convergence.
- The multimodal detection experiment includes only five images and does not provide quantitative performance estimates.
- The exact multimodal model version was not recorded.

The reported results should be interpreted within the specific dataset split and experimental settings rather than as general conclusions about model superiority.

This project is intended for educational and experimental purposes, not safety-critical autonomous driving deployment.

## Technologies

Python · PyTorch · Ultralytics · YOLO26 · YOLO11 · Computer Vision · Object Detection · Transfer Learning · Multimodal LLMs · CUDA · RunPod

## References and Acknowledgments

This project was developed as part of a deep learning course using a D2-City-derived dataset and provided reference materials.

- Che et al. D2-City: A Large-Scale Dashcam Video Dataset of Diverse Traffic Scenarios.
- Lin et al. Microsoft COCO: Common Objects in Context.
- [Ultralytics Framework](https://github.com/ultralytics/ultralytics)
- [YOLO26 Documentation](https://docs.ultralytics.com/models/yolo26/)
- [YOLO11 Documentation](https://docs.ultralytics.com/models/yolo11/)
