---
title: UV-Net machining-feature recognition
emoji: 🛠️
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Upload a STEP part, get a machining feature on every face
---

# UV-Net machining-feature recognition

Upload a single-solid STEP file and see each B-rep face labelled with one of the 25 MFCAD++ machining
features. The model is [UV-Net](https://arxiv.org/abs/2006.10211) (Jayaraman et al., CVPR 2021), re-implemented
on PyTorch Geometric in [UV-Net-PyGeometric](https://github.com/aumrawal/UV-Net-PyGeometric), and reaches
99.00% per-face accuracy on the MFCAD++ test split.

Training data: [MFCAD++](https://pure.qub.ac.uk/en/datasets/mfcad-dataset-dataset-for-paper-hierarchical-cadnet-learning-from/)
by Colligan, Robinson, Nolan, Hua and Cao (Queen's University Belfast, 2022), licensed CC BY. Code: MIT, including
the original UV-Net notice (© Autodesk).
