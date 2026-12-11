# Isolated word recognition: Feed-Forward Network and Transformer

Notebook for the EEEM030 Speech & Audio Processing & Recognition group report (Group 2, University of Surrey, 2026).

It covers data preparation, a feed-forward network (NumPy and PyTorch), manual backpropagation, scaled dot-product and multi-head attention, and a two-block Transformer encoder for eleven isolated English words (*h*-vowel-*d*).

## Contents

- `ssp-coursework.ipynb`: the full team notebook, with one part per technical chapter of the report.
  - **Part 1 (Section 2):** speaker-disjoint data split, 80-bin log-mel spectrograms, and FFN forward pass in NumPy and PyTorch.
  - **Part 2 (Section 3):** manual backpropagation derivation, NumPy vs PyTorch verification, regularisation, and learning-rate schedules.
  - **Part 3 (Section 4):** scaled dot-product and multi-head attention from scratch, PyTorch equivalence check, worked example, and mel-frame attention maps.
  - **Part 4 (Section 5):** two-block pre-norm Transformer encoder, 5-seed evaluation, ablations, and sequence-length timing.

## Environment and Running

Tested with Python 3.13.12 and PyTorch 2.11.0 on CPU (also runs in Google Colab).

```bash
pip install numpy matplotlib librosa soundfile torch torchaudio scikit-learn jupyter
```

Place the EEEM030 coursework development and evaluation audio directories in the paths configured at the top of `ssp-coursework.ipynb`, then run all cells top to bottom (`seed = 30` for the FFN and attention checks; seeds `30–34` for the Transformer runs).

## Authors

Sameer Ahmed, Khadeejah Dawood, Fiyinfoluwa Akano and Sourav Sen.
