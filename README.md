# SpatialVID Annotation Pipeline

A pipeline for generating dense video annotations from the [SpatialVID](https://huggingface.co/datasets/SpatialVID/SpatialVID) dataset. Each RGB video is processed to produce:

- **Surface normals** — [NormalCrafter](https://github.com/Binyr/NormalCrafter)
- **Depth (feed-forward)** — [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) (vitl)
- **Depth (diffusion)** — [DVD](https://github.com/EnVision-Research/DVD)

---

## Directory structure

```
plan_lab/
├── scripts/
│   ├── data_download.py        # download SpatialVID groups from HuggingFace
│   ├── unzip.py                # extract downloaded .tar.gz archives
│   ├── verify.py               # check extraction completeness
│   ├── normals/
│   │   ├── setup.sh            # install NormalCrafter dependencies
│   │   └── run_normals.py      # run surface normals pipeline
│   ├── depth/
│   │   ├── install.sh          # install Video Depth Anything dependencies
│   │   └── run_depth.py        # run Video Depth Anything pipeline
│   └── depth_temp/
│       ├── install.sh          # install DVD dependencies
│       └── run_depth_temp.py   # run DVD depth pipeline
├── spatial_vid/                # raw .tar.gz archives (gitignored)
├── spatial_vid_extracted/      # extracted RGB videos (gitignored)
├── spatial_vid_processed/      # generated annotations (gitignored)
│   ├── normals/
│   ├── depth/
│   └── depth_temp/
└── models/                     # cloned model repos (gitignored)
```

---

## Data preparation

Download groups from HuggingFace (requires `HF_TOKEN` for gated access):

```bash
python scripts/data_download.py --start 1 --end 10 --out_dir spatial_vid --token $HF_TOKEN
```

Extract archives:

```bash
python scripts/unzip.py --input_dir spatial_vid --output_dir spatial_vid_extracted --workers 8
```

Each group produces a `group_XXXX/` directory of `.mp4` files under `spatial_vid_extracted/`.

---

## Surface normals — NormalCrafter

**Setup** (conda env `REN` recommended):

```bash
bash scripts/normals/setup.sh
```

**Test single video:**

```bash
python scripts/normals/run_normals.py --video_path <path>.mp4 --profile
```

**Batch:**

```bash
python scripts/normals/run_normals.py --start_group 1 --end_group 10
```

Key args: `--window_size 14`, `--target_fps 15`

---

## Depth — Video Depth Anything (vitl)

**Setup:**

```bash
bash scripts/depth/install.sh
```

Downloads `video_depth_anything_vitl.pth` (~1.3 GB) from HuggingFace.

**Test single video:**

```bash
python scripts/depth/run_depth.py --video_path <path>.mp4 --profile
```

**Batch:**

```bash
python scripts/depth/run_depth.py --start_group 1 --end_group 10
```

Key args: `--encoder vitl`, `--input_size 518`, `--max_res 1280`, `--target_fps 15`

---

## Depth — DVD (WanVideo-based diffusion)

**Setup** (requires CUDA ≥ 12.8 for torch 2.8.0):

```bash
conda env create -f scripts/depth_temp/environment.yml
conda activate depth_temp
```

Or manually:

```bash
conda create -n depth_temp python=3.12 -y
conda activate depth_temp
bash scripts/depth_temp/install.sh
```

Downloads the DVD checkpoint and the Wan2.1-T2V-1.3B base model on first run.

**Test single video:**

```bash
python scripts/depth_temp/run_depth_temp.py --video_path <path>.mp4 --profile
```

**Batch (single GPU):**

```bash
python scripts/depth_temp/run_depth_temp.py --start_group 1 --end_group 10
```

**Batch (multi-GPU — auto-detects all available GPUs):**

```bash
python scripts/depth_temp/run_depth_temp.py --start_group 1 --end_group 10 --num_gpus 4
```

**Batch (multi-GPU + multiple workers per GPU, only if VRAM allows):**

```bash
python scripts/depth_temp/run_depth_temp.py --start_group 1 --end_group 10 --num_gpus 4 --videos_per_gpu 4
```

Key args:

| Arg | Default | Description |
|---|---|---|
| `--window_size` | 81 | frames per sliding window |
| `--overlap` | 21 | overlap between windows |
| `--max_res` | 640 | max resolution (long edge) — reduce to save VRAM |
| `--target_fps` | 15 | target FPS for processing |
| `--num_gpus` | auto | number of GPUs to use (defaults to all available) |
| `--videos_per_gpu` | 1 | parallel workers per GPU — increase only if VRAM permits |
| `--profile` | off | print per-video timing breakdown |
| `--quiet` | off | suppress model loading output |

**Environment setup:**

```bash
conda env create -f scripts/depth_temp/environment.yml
conda activate depth_temp
```

> On 4× A100 80GB with `--num_gpus 4 --videos_per_gpu 4`, each GPU uses ~25GB VRAM at 100% utilization.

---

## Notes

- All pipelines write to `.tmp.mp4` and rename atomically on success — safe to interrupt and resume.
- Progress bars show per-group and per-video status with skip counting for already-processed videos.
- Outputs are saved under `spatial_vid_processed/<modality>/group_XXXX/<video_uuid>.mp4`, mirroring the input structure.
