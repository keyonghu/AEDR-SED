# AEDR-SED

Implementation of **AEDR-SED: Acoustic Edge-Driven Reset with Reliability-Aware
Supervision for Sound Event Detection**.

AEDR-SED combines acoustic edge-driven temporal refinement, online
reliability-aware supervision, and a directional boundary loss. BEATs provides
the pre-trained acoustic encoder.

## Setup

Use Python 3.11 and install compatible PyTorch, torchvision, and torchaudio
builds for your platform. Then install the project dependencies:

```bash
python -m pip install --upgrade "numpy<2" "setuptools<81" wheel "Cython>=3,<4"
python -m pip install --no-build-isolation --no-deps "sed_scores_eval==0.0.4"
python -m pip install -r requirements.txt
python -m pip check
```

Source builds of `sed_scores_eval` require a C/C++ compiler. On Windows,
install Microsoft C++ Build Tools with an MSVC compiler and Windows SDK.

## Data access

Download and prepare the datasets from their original providers:

- [AudioSet Strong](https://research.google.com/audioset/download_strong.html):
  strong event annotations, the MID-to-name map, and recording access details.
- [DESED synthetic](https://zenodo.org/records/6026841): download and extract
  `dcase_synth.zip` for the synthetic soundscapes used by this implementation.

Set `DATASET`, `AUDIOSET_PATHS`, or `DESED_ROOT` in `config.py` to the local
dataset locations. Configure the training, development, and evaluation
annotations separately. AudioSet WAV basenames correspond to the segment IDs
in the strong annotations.

## Released AudioSet Strong metadata

The `metadata/` directory contains the recording inventory and fixed class map:

- [`audioset_inventory.tsv`](metadata/audioset_inventory.tsv): one row per
  matched recording, with `split` (`train` or `eval`), `segment_id`, and
  `filename` columns.
- [`audioset_class_mapping.tsv`](metadata/audioset_class_mapping.tsv):
  `class_index`, `mid`, `display_name`, and `shared_with_eval` columns.

| Split | Annotated recordings | Eligible recordings | Matched WAV files | Missing local WAV files |
| --- | ---: | ---: | ---: | ---: |
| Training | 103,463 | 103,463 | 79,564 | 23,899 |
| Evaluation | 16,996 | 16,986 | 14,038 | 2,948 |

Eligibility requires a label in the fixed training vocabulary and an event
offset greater than its onset. Ten evaluation recordings contain only labels
outside this vocabulary and are excluded before matching. Matching uses the
WAV filenames present in the local audio directory. Missing counts identify
eligible recordings absent from that directory. Source availability and
download failures limited the local recording collection.

AudioSet MIDs are mapped to display names and encoded in the fixed order in
`models/class_names.py`. The zero-based `class_index` identifies each of the
447 classifier outputs. The `shared_with_eval` flag identifies the 407 labels
shared by the complete training and evaluation annotation vocabularies.
Metrics are computed over mapped classes represented in the configured
evaluation annotations.

To reproduce the released subset, select the listed recordings for each split
and pair them with their original strong event annotations.

SHA-256 checksums:

```text
a1aaf8fb536f1ebe5d8a743d5d719d471518c1fafb37c43029c68547bcff642b  audioset_inventory.tsv
ed13e25ace19c85a3da201081a058af3202028c80eda31ff0a6d34938abe3818  audioset_class_mapping.tsv
```

## Train

After configuring the datasets, run:

```bash
python train.py
```

The default preset trains the complete AEDR-SED model with residual AEDR,
OSFND, and directional boundary supervision. To select DESED explicitly:

```bash
python train.py --dataset desed
```

Training initialization uses `BEATs_weak.pt`. The file is downloaded on first
use to `checkpoints/pretrained/` from the address in `config.py`. For offline
use, place the file in that directory before training.

## Evaluate and infer

Evaluate a trained AEDR-SED checkpoint:

```bash
python evaluation.py --checkpoint /path/to/selected.ckpt
```

Evaluation uses `sed_scores_eval` 0.0.4, seven-frame median filtering,
`dtc_threshold=0.7`, `gtc_threshold=0.7`, `alpha_ct=0`, `alpha_st=1`, and
`max_efpr=100` per hour. Macro-averaged PSDS1 is the mean of the class-wise
scores returned by the same evaluation call.

Run detection on one audio recording:

```bash
python inference.py --audio_file /path/to/audio.wav \
  --checkpoint /path/to/selected.ckpt
```

For DESED checkpoints, add `--dataset desed` to evaluation and inference.
Use the model settings associated with the selected checkpoint.

## Source attribution

Component sources are listed in `ACKNOWLEDGEMENTS.md`. Copyright and license
notices are retained in `LICENSE` and the corresponding source files.
