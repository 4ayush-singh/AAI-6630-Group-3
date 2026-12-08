# Detection, Cropping and Recognition Module (Vaibhavi Bogaraja Raj)

**AAI 6630 Computer Vision · XN Project · Group 3**
Branch: `vaibhavi-detection-recognition` · Folder: `detection_recognition/`

This folder contains my part of the group pipeline. It takes research-paper PDFs, finds every molecule drawing on every page, crops each one, and converts each crop into a SMILES string. It also contains the Phase 1 benchmark that chose the recognition model, and an evaluation step that scores the output against the course ground truth.

```
PDF ─► render pages ─► detect molecules ─► crop ─► recognise (image → SMILES) ─► validate ─► evaluate
        pypdfium2       MolDetV2 / OpenCV    OpenCV   MolGlyph / MolScribe           RDKit      vs ground truth
```

## Results at a glance

| | Result |
|---|---|
| **Phase 2 pipeline, six course PDFs** | **65 of 222** molecules extracted exactly right · precision **0.707** · recall **0.293** · **F1 0.414** |
| Best paper (paper 1) | **17 of 17** molecules correct (F1 0.971) |
| **Phase 1 benchmark, BioVista (8,861 images)** | MolGlyph **0.763** vs MolScribe **0.461** official accuracy, matching published scores (0.764 / 0.455) |

---

## Phase 2: Pipeline results on the six course PDFs

Settings: MolDetV2 detector (confidence 0.15), MolGlyph recogniser, pages rendered at 300 DPI, CPU (Apple M-series laptop). Scored per paper against the course ground truth of 222 molecules.

| Paper | True molecules | Predicted (full molecules) | Correct | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 1 | 17 | 18 | 17 | 0.944 | 1.000 | **0.971** |
| 2 | 34 | 15 | 12 | 0.800 | 0.353 | 0.490 |
| 4 | 61 | 23 | 14 | 0.609 | 0.230 | 0.333 |
| 6 | 1 | 2 | 0 | 0.000 | 0.000 | 0.000 |
| 16 | 4 | 8 | 2 | 0.250 | 0.500 | 0.333 |
| 19 | 105 | 26 | 20 | 0.769 | 0.190 | 0.305 |
| **All** | **222** | **92** | **65** | **0.707** | **0.293** | **0.414** |

### How the pipeline improved

Each row is one change, tested on the same six PDFs and ground truth.

| Version | Correct | Precision | Recall | F1 |
|---|---|---|---|---|
| OpenCV detector + MolScribe | 31 | 0.208 | 0.140 | 0.167 |
| OpenCV detector + MolGlyph | 45 | 0.341 | 0.203 | 0.254 |
| OpenCV detector, threshold lowered 0.55 → 0.45 | 45 | 0.302 | 0.203 | 0.243 |
| MolDetV2 + MolGlyph | 63 | 0.244 | 0.284 | 0.262 |
| + Markush cores set aside in scoring | 63 | 0.708 | 0.284 | 0.405 |
| + 300 DPI, MolDetV2 confidence 0.15 (**current**) | **65** | **0.707** | **0.293** | **0.414** |

What each step showed:
- **MolGlyph beats MolScribe on real papers too:** 45 vs 31 correct on identical crops, consistent with the Phase 1 benchmark.
- **A lower detection threshold did not help:** it added 17 crops but no correct molecules.
- **A trained detector helped most:** replacing the rule-based OpenCV detector with MolDetV2 found 40% more correct molecules (45 → 63).
- **Setting aside Markush outputs raised precision from 24% to 71%:** these are R-group cores and fragments, not complete molecules.

### Where the missing molecules are lost

Of the 157 molecules not recovered:

| Cause | Molecules | Share |
|---|---|---|
| In **R-group tables** (one core drawing + a table of substituents) in papers 2, 4 and 19, so no complete molecule is ever drawn | 141 | 90% |
| Detected but **read slightly wrong** (mostly one substituent, e.g. methoxy read as ethoxy; two cases differ only in stereochemistry or notation) | 16 | 10% |

The pipeline already extracts the cores and fragments of these tables (157 Markush outputs), but does not yet combine them. **R-group enumeration** (core + table entries → full molecules) is therefore the largest remaining improvement.

Sample outputs from this run, including correct predictions, near misses and Markush cores, are in [`examples/phase2/`](examples/phase2/). Full module documentation (pretrained models, preprocessing, why no data augmentation) is in [`src/pipeline/README.md`](src/pipeline/README.md).

---

## Phase 1: Benchmark on BioVista

Both recognisers were benchmarked on all 8,861 images of BioVista's OCSR set (Yan et al., 2026) on a Google Colab T4 GPU, using BioMiner's official matcher.

| Tool | Full | Chiral | Markush | All (95% CI) | Published All |
|---|---|---|---|---|---|
| MolGlyph | 0.757 | 0.503 | 0.770 | **0.763** (0.733–0.791) | 0.764 |
| MolScribe | 0.704 | 0.486 | 0.170 | **0.461** (0.429–0.495) | 0.455 |

Key findings:
- The benchmark **reproduces the published scores** to within 0.001 (MolGlyph) and 0.006 (MolScribe).
- **MolGlyph's lead comes from Markush structures** (77% vs 17%), but only those with a single R-group (83%); with three or more it drops to 4%.
- **MolScribe is better on very large molecules** (above 40 atoms: 0.50 vs 0.41).
- **MolScribe's confidence score is well calibrated:** accuracy rises from 6% in its lowest-confidence fifth to 82% in its highest.

Full Phase 1 outputs are in `results/` of the original benchmark repository (github.com/vaibhavi-tec/ocsr-benchmark).

### From benchmark to real papers

MolGlyph reads **76%** of pre-cropped BioVista images correctly, but the pipeline recovers **29%** of the molecules in the six course PDFs. The gap is mostly not recognition: on real papers the molecules must first be found, and most of the missing ones are spread across R-group tables rather than drawn individually. When the pipeline does output a complete molecule, it is right 71% of the time.

---

## How to run

### Setup (once)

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

MolGlyph is a gated model: accept its terms at https://huggingface.co/jiaxianustc/MolGlyph first. Model weights download automatically into `models/` on first use.

### Phase 2 pipeline

Put the PDFs (and the ground-truth CSV) in a `pdfs/` folder inside `detection_recognition/`, then:

```bash
python src/run_pipeline.py --pdf_dir pdfs                              # detect + crop + recognise
python src/evaluate_pipeline.py --ground_truth pdfs/ground_truth.csv   # score against ground truth
```

Options: `--detector opencv` (rule-based baseline), `--tool molscribe` (alternative recogniser), `--detect-only` (crops only). All settings are in `config.yaml`.

Outputs in `pipeline_out/`: `crops/` (one PNG per molecule), `debug/` (pages with detection boxes), `crops.csv`, `predictions.csv`, `evaluation_summary.csv`, `matches.csv`. Column definitions for hand-off to the next stage are in [`docs/pipeline_interface.md`](docs/pipeline_interface.md).

### Phase 1 benchmark

```bash
python scripts/download_data.py        # BioVista OCSR set into data/biovista
python tests/test_metrics.py           # 28 metric checks
python src/run_benchmark.py --limit 5  # quick check; full run: notebooks/run_on_colab.ipynb on a GPU
```

## Folder structure

```
detection_recognition/
├── README.md                    this file
├── config.yaml                  all settings (detector, recogniser, DPI, thresholds, paths)
├── requirements.txt             pinned dependencies (Python 3.10)
├── src/
│   ├── run_pipeline.py          Phase 2: PDFs → crops → SMILES
│   ├── evaluate_pipeline.py     Phase 2: score predictions against ground truth
│   ├── run_benchmark.py         Phase 1: BioVista benchmark
│   ├── pipeline/                detection (MolDetV2, OpenCV), recognition, evaluation + module README
│   ├── tools/                   MolGlyph and MolScribe wrappers
│   ├── data.py, metrics.py      dataset loading and metrics (shared)
├── docs/pipeline_interface.md   CSV formats passed between stages
├── examples/phase2/             sample outputs from the six-PDF run
├── notebooks/run_on_colab.ipynb full Phase 1 benchmark on a Colab GPU
├── scripts/                     dataset download, vendoring script
├── tests/test_metrics.py        metric tests
└── third_party/biominer_molscribe/  BioMiner's MolScribe/MolGlyph code (MIT, unmodified)
```

`pdfs/`, `pipeline_out/`, `data/`, `models/`, `.venv/` and `.env` are excluded from Git.

## Known issues and next steps

- **R-group tables are not enumerated yet**, the main cause of low recall (141 of 157 missing molecules).
- **Molecules named only in text** cannot be found by a vision-only pipeline; a name-to-structure step would be needed.
- **Small substituent misreads** by MolGlyph (16 molecules); a MolScribe fallback for invalid or uncertain outputs could recover some.
- **Paper 6 and paper 16** score poorly (0 of 1 and 2 of 4); their debug pages should be inspected.
- The OpenCV detector's rules were tuned on two papers; MolDetV2 is the default.

## References

- Yan, J., et al. (2026). *BioMiner: A multi-modal system for automated mining of protein-ligand bioactivity data from literature* (arXiv:2604.21508). https://github.com/jiaxianyan/BioMiner
- Qian, Y., et al. (2023). MolScribe: Robust molecular structure recognition with image-to-graph generation. *Journal of Chemical Information and Modeling, 63*(7), 1925–1934.
- MolDetV2: Uni-Parser Team (2025), https://huggingface.co/UniParser/MolDetv2
- The code in `third_party/biominer_molscribe/` is BioMiner's, included unmodified under its MIT license.
