# XN Pipeline Module: PDF → Molecule Crops → SMILES

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/4ayush-singh/AAI-6630-Group-3/blob/vaibhavi-detection-recognition/detection_recognition/notebooks/run_on_colab.ipynb)

Detection, cropping and recognition module for the XN Project (AAI 6630 Computer Vision, Northeastern University, Group 3). **Author:** Vaibhavi Bogaraja Raj · **Branch:** `vaibhavi-detection-recognition` · **Folder:** `detection_recognition/`

This module takes research-paper PDFs, finds every molecule drawing on every page, crops each one, and converts it to a SMILES string. It includes the Phase 1 benchmark used to choose the recognition model (Assignments 1.2/1.3) and the Phase 2 pipeline built on that choice (Assignment 2.3). Each part runs from one command.

**Headline results**
- **Phase 2, six course PDFs:** 65 of 222 molecules extracted exactly right; precision 0.707, recall 0.293, F1 0.414. Paper 1: 17 of 17 correct.
- **Phase 1, BioVista (all 8,861 images):** MolGlyph 0.763 vs MolScribe 0.461 official accuracy, matching the published 0.764 and 0.455.

## Tool stack

| Stage | Tool | What it does here |
|---|---|---|
| Page rendering | pypdfium2 | Renders each PDF page to an image at 300 DPI, which also captures vector-drawn molecules |
| Text layer | pdfplumber | Reads word positions so the OpenCV detector can mask body text |
| Detection (default) | **MolDetV2** (YOLO11-nano, pretrained) | Draws a box around every molecule drawing on a page |
| Detection (baseline) | **OpenCV** rules | Ink blobs scored on rings, bond angles, colour, ink density and axis lines |
| Cropping and overlays | OpenCV | Cuts each box from the page with a margin; draws debug pages with boxes |
| Image → SMILES (default) | **MolGlyph** (BioMiner's OCSR model) | Predicts extended SMILES, converted to plain SMILES with BioMiner's own translator |
| Image → SMILES (alternative) | **MolScribe** | Image-to-graph model, with a confidence score per prediction |
| Validation | RDKit | Parses and canonicalises SMILES, computes InChIKeys and fingerprints |
| Evaluation | RDKit + pandas | Official BioVista matcher, exact match, Tanimoto, precision/recall/F1 |

All models are pretrained and used for **inference only**: nothing is trained or fine-tuned, so there are no epochs and no data augmentation.

## Two modes

**Pipeline mode (Phase 2).** Runs the full PDF → crops → SMILES pipeline on a folder of PDFs and scores the output per paper against a ground-truth CSV (paper ID, name, SMILES). Tested on the six course-provided PDFs (papers 1, 2, 4, 6, 16, 19) with 222 ground-truth molecules.

**Benchmark mode (Phase 1).** Runs MolGlyph and MolScribe on the BioVista OCSR task (Yan et al., 2026): 8,861 pre-cropped molecule images from 335 papers, each with an expert SMILES label. The dataset downloads with one command.

## Repository map

```
detection_recognition/
├── README.md                     this file
├── requirements.txt              pinned dependencies (Python 3.10)
├── config.yaml                   every setting: detector, recogniser, DPI, thresholds, paths
├── .env.example                  template for the Hugging Face token (real .env is git-ignored)
├── src/
│   ├── run_pipeline.py           Phase 2 entry point: PDFs → crops → SMILES
│   ├── evaluate_pipeline.py      Phase 2 scoring against the ground truth
│   ├── run_benchmark.py          Phase 1 entry point: BioVista benchmark
│   ├── pipeline/
│   │   ├── detect_moldet.py      MolDetV2 detector
│   │   ├── detect.py             OpenCV rule-based detector
│   │   ├── recognize.py          runs the recogniser on every crop, validates with RDKit
│   │   ├── evaluate.py           per-paper matching, precision/recall/F1
│   │   └── README.md             module documentation (models, preprocessing, choices)
│   ├── tools/                    MolGlyph and MolScribe wrappers behind one interface
│   ├── data.py                   BioVista loader (images matched to labels by filename)
│   └── metrics.py                official matcher, exact match, Tanimoto, validity
├── docs/pipeline_interface.md    CSV formats passed between pipeline stages
├── examples/phase2/              sample inputs and outputs from the six-PDF run
├── notebooks/run_on_colab.ipynb  one-click Colab run of the Phase 1 benchmark
├── scripts/                      dataset download; vendoring script
├── tests/test_metrics.py         28 checks on the metrics
└── third_party/biominer_molscribe/  BioMiner's MolScribe/MolGlyph code (MIT, unmodified)
```

`pdfs/`, `pipeline_out/`, `data/`, `models/`, `.venv/` and `.env` are git-ignored.

## Quick start on Google Colab (Phase 1 benchmark)

1. Click the **Open in Colab** badge.
2. **Runtime → Change runtime type → T4 GPU.**
3. Add your Hugging Face token under the key icon (**Secrets**) as `HF_TOKEN`, with notebook access on.
4. **Runtime → Run all.** Setup takes about 3 minutes, and the full benchmark about 50 minutes for both tools. It ends by downloading `results.zip`.

The vendored code needs Python 3.10, while Colab ships a newer Python, so the notebook builds a private Python 3.10 environment with `uv`.

## Local setup

Python 3.10, macOS or Linux (Windows via WSL2). A GPU is optional: the six-PDF pipeline runs on a laptop CPU in about 10 minutes.

```bash
git clone https://github.com/4ayush-singh/AAI-6630-Group-3.git
cd AAI-6630-Group-3
git checkout vaibhavi-detection-recognition
cd detection_recognition

uv venv --python 3.10 .venv          # install uv first: brew install uv (or pip install uv)
source .venv/bin/activate
uv pip install -r requirements.txt

cp .env.example .env                 # paste a Hugging Face Read token as HF_TOKEN=...
```

MolGlyph is a gated model: accept its terms at https://huggingface.co/jiaxianustc/MolGlyph before the first run. Model weights (MolGlyph 1.7 GB, MolScribe 1.1 GB, MolDetV2 5.5 MB) download automatically into `models/` on first use.

## Running

```bash
# 1. Check the install (no models or data needed)
python tests/test_metrics.py

# 2. Phase 2 pipeline: put the PDFs and ground-truth CSV in pdfs/, then
python src/run_pipeline.py --pdf_dir pdfs                              # detect, crop, recognise
python src/evaluate_pipeline.py --ground_truth pdfs/ground_truth.csv   # score per paper

# 3. Phase 1 benchmark
python scripts/download_data.py                  # BioVista OCSR set into data/biovista
python src/run_benchmark.py --limit 5            # quick check on CPU
python src/run_benchmark.py                      # all 8,861 images (GPU recommended)
```

Useful options: `--detector opencv` (rule-based detector), `--tool molscribe` (alternative recogniser), `--detect-only` (crops only), `--limit N --seed S` (reproducible sample). Every other setting lives in `config.yaml`. PDFs are linked to paper IDs by the number in the file name (for example `4.pdf` → paper 4).

## Outputs

| File | Mode | Contents |
|---|---|---|
| `pipeline_out/crops/` | pipeline | One PNG per detected molecule |
| `pipeline_out/debug/` | pipeline | Every page with its detection boxes and scores |
| `pipeline_out/crops.csv` | pipeline | PDF, page, box position and crop path for each detection |
| `pipeline_out/predictions.csv` | pipeline | Predicted SMILES per crop, canonical SMILES, validity and Markush flags, runtime |
| `pipeline_out/evaluation_summary.csv` | pipeline | Precision, recall and F1 per paper and overall |
| `pipeline_out/matches.csv` | pipeline | Each prediction paired with its closest ground-truth molecule |
| `results/<tool>_predictions.csv` | benchmark | Every prediction with its per-image metrics |
| `results/summary.json` | benchmark | All metrics by structure type, plus run details (git commit, versions, seed) |
| `results/comparison.csv` | benchmark | Both tools side by side, with published scores |

## Metrics

| Metric | Definition |
|---|---|
| Official accuracy | BioMiner's matcher: neutralise charges, canonicalise, ignore the first `[1*]` label, require identical strings. Used for comparison with the published scores |
| Exact match | Identical InChIKey (same molecule, including stereochemistry) |
| Exact match, no stereo | Identical first InChIKey block (same atoms and bonds) |
| Tanimoto similarity | Morgan fingerprints, radius 2, 2,048 bits; partial credit for near-misses |
| Valid SMILES rate | Share of predictions RDKit parses as a single molecule |
| Precision / recall / F1 (pipeline) | Per paper, predictions paired one-to-one with ground-truth molecules (exact first, then by similarity) |
| Speed | Seconds per image or per crop |

Markush outputs (containing `*`) are R-group cores, not complete molecules, so they are set aside before pipeline scoring. The metrics were validated by scoring every BioVista label against itself (official accuracy 0.9992).

## Results

### Phase 2: pipeline on the six course PDFs

MolDetV2 (confidence 0.15) + MolGlyph, 300 DPI, Apple M-series CPU. Sample outputs are in `examples/phase2/`.

| Paper | True molecules | Predicted | Correct | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 1 | 17 | 18 | 17 | 0.944 | 1.000 | **0.971** |
| 2 | 34 | 15 | 12 | 0.800 | 0.353 | 0.490 |
| 4 | 61 | 23 | 14 | 0.609 | 0.230 | 0.333 |
| 6 | 1 | 2 | 0 | 0.000 | 0.000 | 0.000 |
| 16 | 4 | 8 | 2 | 0.250 | 0.500 | 0.333 |
| 19 | 105 | 26 | 20 | 0.769 | 0.190 | 0.305 |
| **All** | **222** | **92** | **65** | **0.707** | **0.293** | **0.414** |

**Development steps** (same PDFs and ground truth):

| Version | Correct | Precision | Recall | F1 |
|---|---|---|---|---|
| OpenCV detector + MolScribe | 31 | 0.208 | 0.140 | 0.167 |
| OpenCV detector + MolGlyph | 45 | 0.341 | 0.203 | 0.254 |
| OpenCV, threshold lowered 0.55 → 0.45 | 45 | 0.302 | 0.203 | 0.243 |
| MolDetV2 + MolGlyph | 63 | 0.244 | 0.284 | 0.262 |
| + Markush outputs set aside in scoring | 63 | 0.708 | 0.284 | 0.405 |
| + 300 DPI, MolDetV2 confidence 0.15 (**current**) | **65** | **0.707** | **0.293** | **0.414** |

### Phase 1: benchmark on BioVista

All 8,861 images, Google Colab T4 GPU, official accuracy with paper-level bootstrap 95% confidence intervals.

| Tool | Full | Chiral | Markush | All (95% CI) | Published All | Seconds/image |
|---|---|---|---|---|---|---|
| MolGlyph | 0.757 | 0.503 | 0.770 | **0.763** (0.733–0.791) | 0.764 | 0.137 |
| MolScribe | 0.704 | 0.486 | 0.170 | **0.461** (0.429–0.495) | 0.455 | 0.202 |

The benchmark reproduces the BioMiner authors' published scores to within 0.001 for MolGlyph and 0.006 for MolScribe, which supports both the pipeline and the image-to-label matching.

### Key findings

- **MolGlyph is the better recogniser, in both settings.** It led on BioVista (0.763 vs 0.461) and on identical crops from the course PDFs (45 vs 31 correct), and it is faster.
- **A trained detector was the biggest single gain.** Swapping the OpenCV rules for MolDetV2 raised correct molecules from 45 to 63, while lowering the OpenCV threshold added 17 crops and no correct molecules.
- **When the pipeline outputs a complete molecule, it is usually right** (71% precision). Clean drug-like drawings work best: paper 1 is fully recovered.
- **R-group tables cause 90% of the missing molecules.** Of the 157 not recovered, 141 sit in tables where one core drawing stands for many molecules (papers 2, 4 and 19). The pipeline already extracts these cores and fragments but does not yet combine them.
- **Recognition errors are a small share and mostly minor.** 16 missing molecules were read slightly wrong, usually one substituent (for example methoxy read as ethoxy).
- **MolGlyph's Markush strength is narrow.** On BioVista it gets 83% of single-R-group structures but 4% of those with three or more, where MolScribe does better. MolScribe also wins on very large molecules (above 40 atoms: 0.50 vs 0.41).
- **MolScribe's confidence is a useful error signal.** Accuracy rises from 6% in its lowest-confidence fifth to 82% in its highest, so it could flag outputs for review.
- **Benchmark accuracy overstates real-world accuracy.** 76% on pre-cropped images becomes 29% recall on full PDFs, mainly because of detection and R-group tables rather than recognition.

## Reproducibility notes

- **No hard-coded paths or credentials.** All paths come from `config.yaml` and resolve from the module folder; the Hugging Face token is read from `.env` or Colab Secrets and never printed.
- **Pinned environment.** Python 3.10 with exact package versions in `requirements.txt`; the same file works on a Mac (CPU) and on Colab (CUDA).
- **Vendored model code.** BioMiner's MolScribe/MolGlyph code is copied unmodified at commit `17c6161`, so results do not change if the upstream repository does.
- **Seeded sampling and run records.** Benchmark samples use a fixed seed, and each run saves the git commit, package versions and settings.
- **Resumable runs.** The benchmark saves progress every 200 images, so an interrupted Colab run continues where it stopped.
- **Stage interfaces.** Detection and recognition communicate only through `crops.csv` and `predictions.csv`, so teammates can swap in another detector or recogniser.

## Known limitations

- **R-group enumeration is not implemented yet.** It is the largest remaining gain (up to 141 molecules).
- **Molecules named only in text** cannot be found by a vision-only pipeline; a name-to-structure step would be needed.
- **Scoring is per paper, not per position**, because the course ground truth has no page or box locations.
- **Seven BioVista labels cannot be scored**, even against themselves. All contain boron; they are kept, matching the published evaluation.
- **RDKit version differs from BioMiner's** (2026.09.1 vs 2022.9.5), which may shift a few canonical SMILES and explains small score differences.
- **The OpenCV detector's rules were tuned on two papers.** MolDetV2 is now the default.
- **Paper 6 (0 of 1) and paper 16 (2 of 4)** score poorly and need their debug pages inspected.

## References

- Qian, Y., Guo, J., Tu, Z., Li, Z., Coley, C. W., & Barzilay, R. (2023). MolScribe: Robust molecular structure recognition with image-to-graph generation. *Journal of Chemical Information and Modeling, 63*(7), 1925–1934. https://doi.org/10.1021/acs.jcim.2c01480
- RDKit: Open-source cheminformatics. https://www.rdkit.org
- Uni-Parser Team. (2025). *MolDetv2* [Model card]. Hugging Face. https://huggingface.co/UniParser/MolDetv2
- Yan, J., Zhu, J., Yang, Y., Liu, Q., Zhang, K., Zhang, Z., Liu, X., Zhang, B., Gao, K., Xiao, J., & Chen, E. (2026). *BioMiner: A multi-modal system for automated mining of protein-ligand bioactivity data from literature* (arXiv:2604.21508). https://github.com/jiaxianyan/BioMiner
