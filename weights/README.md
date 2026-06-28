# Model weights

Model binaries are intentionally excluded from Git. Place downloaded files at
the following paths:

| Checkpoint | Path | SHA-256 |
| --- | --- | --- |
| Segmentation | `weights/seg/best.pth` | `3df058271a24fe9e1cc551d86bf034379126a9c45e5873688fd2390a33eacd30` |
| Classification | `weights/cls/best_fc_stage1_k4.pt` | `f807da7511f7a49ebe1aa2e72b4eb3af12717dbca06fcd237d5c1175d12ebf07` |
| DINOv3 ViT-B/16, training only | `weights/dino/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | `73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c` |

The project checkpoint download links will be added after their GitHub Release
or Hugging Face publication. Obtain the DINOv3 checkpoint through Meta's
official access process:
https://github.com/facebookresearch/dinov3#pretrained-models
