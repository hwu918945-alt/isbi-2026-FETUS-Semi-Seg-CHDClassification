# Vendored DINOv3 subset

This directory contains only the DINOv3 modules required to construct the
ViT-B/16 backbone used by FETUS2026.

- Upstream: https://github.com/facebookresearch/dinov3
- Upstream commit: `91ffb6803c74aeb6927209b82560142743763dd7`
- License: [DINOv3 License](LICENSE.md)

The upstream training, evaluation, dataset, notebook, and distributed-runtime
modules are intentionally not vendored. Files in this directory retain their
original Meta copyright headers and are governed by the DINOv3 License, not
the repository's MIT License.
