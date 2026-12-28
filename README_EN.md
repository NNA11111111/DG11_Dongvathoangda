# How much background should a camera-trap crop keep?

*Tiếng Việt, chi tiết hơn: [README.md](README.md)*

Code, crop lists and predictions for **"How Much Background Should a Camera-Trap Crop Keep? Evidence from New Camera Sites in Two Collections"**.

**Authors:** Nguyen Ngoc Anh¹, Tran Van Triet¹, Huynh Phuong Linh², Huynh Huu Hung¹

¹ The University of Danang - University of Science and Technology · ² Vietnam National University Ho Chi Minh City - Ho Chi Minh City University of Technology

![Crops at four widths](5_hinh/fig1_windows.png)

## What is here

| Folder | Content |
|---|---|
| `1_notebook/` | Seven Kaggle notebooks (2 × T4): download, cropping, feature extraction, linear heads, fine-tuning |
| `2_du_lieu_ket_qua/` | Crop lists and the prediction for every crop, network, width and run |
| `3_phan_tich/` | Analysis from the raw predictions, and the stored results (`so_lieu_*.json`) |
| `4_gia_thuyet/` | The seven hypotheses as written before the runs that test them (in Vietnamese) |
| `5_hinh/` | Figures and the code that draws them |

Images are not included. The notebooks download them from LILA BC: [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps) and [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti), both CDLA-Permissive 1.0.

## Recompute every number (no GPU)

```bash
pip install -r requirements.txt
python kiem_goi.py         # compares all files with SHA256SUMS.txt
python kiem_goi.py chay    # reruns the whole analysis in a temporary folder and compares it with the stored values
```

Both end with `ĐẠT` ("passed"). The five result tables are in [`3_phan_tich/bang_trong_bai.md`](3_phan_tich/bang_trong_bai.md).

## Reading the prediction files

File names follow `<set>_<network>_<crop>.npy`; rows are runs, columns are crops in the order of the list, values are indices into the sorted class list.

- **Sets:** `pred`, `pred2` CCT20 test crops; `p5`–`p7` TRANS Test; `moi`, `m5`–`m7` new Caltech sites; `e5`–`e7` Serengeti test sites; `u5`, `v5` MegaDetector boxes; `b7` one training site left out at a time; `s7` training images reduced like the test images.
- **Networks:** `b`, `s`, `v` DINOv2 ViT-B, ViT-S, ViT-L; `r` ResNet-50; `l` CLIP ViT-L/14; `c` BioCLIP 2; `x`, `y` ViT-B and ViT-S with 518-pixel inputs. Fine-tuned networks are in `ft_*.npz` (one width) and `ng_*.npz` (random widths).
- **Crops:** `p0`–`p100` padding; `d*` 15% window at reduced detail; `k*` gray outside the 15% window; `m100` blurred outside it; `n100`, `s100`, `t100` background from another image; `q15`, `q100` square windows; `full` whole frame.

![Crop types](5_hinh/mau_kieu_cat.png)

## Hypotheses

H3 to H6 were confirmed; H1, H2 and H7 were not. The hypotheses were not registered publicly before the runs, so readers cannot verify the dates.

## License

No license has been chosen yet. Please open an issue to ask before reusing the code or results. The images and annotations keep the license of LILA BC.
