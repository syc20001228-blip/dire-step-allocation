# Accelerating DIRE by Optimizing DDIM Inversion and Reconstruction Step Allocation

This project measures how reducing DDIM inversion and reconstruction budgets affects speed and detection. The main comparison trains aligned 5/5, 10/10 and 20/20 on the same ImageNet–ADM subset.

- **src/** contains extraction, step scheduling, detector training and evaluation.
- **scripts/** contains data preparation and the reproducibility entry point.
- **configs/** fixes model and training settings.
- **results/** contains recorded run evidence, including supplementary experiments.
- **data/** documents archive layout and checkpoint downloads.

## Environment

Python 3.12, Git, PyTorch 2.14.1+cu126 and torchvision 0.29.1+cu126 were used on an NVIDIA RTX 3060 Laptop GPU. A course NVIDIA RTX A5000 supports the same single-GPU setup. Extraction batch size is 1 and its measured peak allocated memory was about 1.6 GiB. Install a CUDA-compatible NVIDIA driver and reserve disk space for the archives and checkpoints.

    python -m venv .venv

Activate .venv with .venv\Scripts\Activate.ps1 in PowerShell or source .venv/bin/activate in Bash. Then run:

    python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
    python -m pip install -r requirements.txt
    python scripts/reproduce.py --bootstrap-only

## Data, training and evaluation

Follow [data and model preparation](data/README.md). Replace the three input paths below with your own.

    python scripts/reproduce.py configs/aligned_5_5.json --data-root /path/to/DiffusionForensics --reconstructor /path/to/256x256_diffusion_uncond.pt --detector-init /path/to/imagenet_adm.pth --output runs/aligned_5_5

Repeat with configs/aligned_10_10.json and configs/aligned_20_20.json and separate output directories. For an end-to-end smoke check, add --smoke and use a separate output directory. Smoke uses four images per class per split, one seed and one epoch.

The main run uses 400 training, 100 validation, and 100 ADM test images. SDv1 and LSUN–LDM tests add 100 images each. The script records the archive names, member names and SHA-256 hashes. Source images are center-cropped to square and resized to 256×256. Aligned DDIM has a shared endpoint at timestep 950. Absolute residuals are stored as PNG. Training uses a ResNet-50 with AdamW, batch size 4, learning rate 1e-4 and 10 epochs for each of seeds 0, 1 and 2. Checkpoint selection uses validation AUC. Test threshold is 0.5.

Each run writes selection.json, extraction metadata and timings, per-seed epoch histories and checkpoints, per-split scores and metrics, and a top-level metrics.json.

| Accuracy at 0.5 | 5/5 | 10/10 | 20/20 |
|---|---:|---:|---:|
| ImageNet–ADM | 92.3% | 86.7% | 84.0% |
| ImageNet–SDv1 | 76.0% | 74.3% | 76.0% |
| LSUN–LDM | 69.7% | 72.7% | 81.7% |

Values are three-seed means on the saved local benchmark subsets. Exact floating-point outcomes can vary with hardware and software. Supplementary experiments use different protocols as noted in the results index.

## Attribution

Base detector, code and dataset: Wang et al., [DIRE for Diffusion-Generated Image Detection](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_DIRE_for_Diffusion-Generated_Image_Detection_ICCV_2023_paper.html), ICCV 2023. The runner fetches the [authors' repository](https://github.com/ZhendongWang6/DIRE) at revision 1f89fff15f0e478307cdea9abdfe06a52fe7838a. DDIM reconstruction uses the upstream [OpenAI guided-diffusion](https://github.com/openai/guided-diffusion) implementation as adapted by DIRE. The project adds step scheduling, extraction, training/evaluation and experiment drivers. Upstream material retains its existing terms. See [AI-use disclosure](AI_DISCLOSURE.md).
