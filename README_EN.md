# How much background should a camera-trap crop keep?

*Tiếng Việt, chi tiết hơn: [README.md](README.md)*

Code, crop lists and predictions for **"How Much Background Should a Camera-Trap Crop Keep? Evidence from New Camera Sites in Two Collections"**.

**Authors:** Nguyen Ngoc Anh¹, Tran Van Triet¹, Huynh Phuong Linh², Huynh Huu Hung¹

¹ The University of Danang - University of Science and Technology · ² Vietnam National University Ho Chi Minh City - Ho Chi Minh City University of Technology

![Crops at four widths](5_hinh/fig1_windows.png)

## Main results

"Significant" means that the 95% confidence interval over camera sites excludes zero.

- At a 224-pixel input, padding by 100% instead of 15%, an extreme setting, cost DINOv2 and ResNet-50 networks 2.75 to 5.51 points at 53 new Caltech sites, with ten training sites. Padding by 40% cost the three main frozen networks under one point, not significantly; ViT-L and the fine-tuned ViT-S did lose significantly (1.01 and 1.86).
- With about 66 training sites, three frozen networks still lost 1.94 to 3.58 points at the same sites, significantly, and BioCLIP 2 still gained. All 100 random sets of ten training sites gave a loss with the three, but its size depended on the set. The original ten gave a larger loss than most.
- For the two DINOv2 models examined, it came mainly from the smaller size of the animal in the input, not from lost detail. Enlarging the 224-pixel crop to 518 pixels, which adds no detail, gained 4.42 (ViT-B) and 7.13 points (ViT-S). Enlarging the 15% crop in the same way gained only 0.71 and 2.79, significantly less. With 518-pixel inputs these two networks no longer lost significantly at these sites. ResNet-50 did not benefit: enlarging cost it 4.22 points.
- Fine-tuning with random resized crops reduced the loss. At the 53 sites it stayed significant for ViT-S (4.29 points) but not for ResNet-50 (1.62). This was run once, in Caltech only.
- In Snapshot Serengeti there was no significant average loss, and six of nine networks were significantly better at 100%. Small animals gained from wide crops; some larger ones lost. Cropping without padding cost seven of eight networks 0.98 to 3.13 points.
- The best width depends on network, collection and animal size. Test it on left-out sites. Otherwise, 10 to 25% is a fair default: averaged over networks, the four widths tested there were nearly equal, but for a single network they differed by up to 1.6 points.

## What is here

| Folder | Content |
|---|---|
| `1_notebook/` | Ten Kaggle notebooks (2 × T4; there is no run 8): download, cropping, feature extraction, linear heads, fine-tuning |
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

Both end with `ĐẠT` ("passed"). `requirements_da_thu.txt` pins the exact versions used (Python 3.13). An earlier version of this repository could report a mismatch in `so_lieu_v4.json` on some CPUs, in an auxiliary number not used in the paper; the resampling now uses integer and 64-bit arithmetic. The five tables, the values of Figure 3 and further checks are in [`3_phan_tich/bang_trong_bai.md`](3_phan_tich/bang_trong_bai.md).

## Reading the prediction files

File names follow `<set>_<network>_<crop>.npy`; rows are runs, columns are crops in the order of the list, values are indices into the sorted class list.

- **Sets:** `pred`, `pred2` CCT20 test crops; `p5`–`p7`, `p9`, `p10` TRANS Test; `moi`, `m5`–`m7`, `m9`–`m11` new Caltech sites; `t10r` 100 random sets of ten training sites (5,057 crops at 42 fixed test sites), `t10c` five five-fold splits of 83 Caltech sites (sites and splits in `vt_chia.json`, 12 classes); `e5`–`e7`, `e9` Serengeti test sites; `u5`, `v5` MegaDetector boxes; `b7` one training site left out at a time; `s7` training images reduced like the test images.
- **Networks:** `b`, `s`, `v` DINOv2 ViT-B, ViT-S, ViT-L; `r` ResNet-50; `l` CLIP ViT-L/14; `c` BioCLIP 2; `x`, `y`, `z` ViT-B, ViT-S and ResNet-50 with 518-pixel inputs. Fine-tuned networks are in `ft_*.npz` (one width), `ng_*.npz` (random widths) and `rrc_*.npz` (random resized crops, Caltech).
- **Crops:** `p0`–`p100` padding; `d*` 15% window at reduced detail; `k*` gray outside the 15% window; `m100` blurred outside it; `h15`, `h100` the 15% and 100% windows at 224 pixels, enlarged to 518 without new detail; `n100`, `s100`, `t100` background from another image; `q15`, `q100` square windows; `full` whole frame.

![Crop types](5_hinh/mau_kieu_cat.png)

## Hypotheses

H3 to H6 were confirmed; H1, H2 and H7 were not. The hypotheses were not registered publicly before the runs, so readers cannot verify the dates. All other analyses are exploratory, including 518-pixel inputs, other training sites and random resized crops (runs 9 to 11); how to read runs 9, 10 and 11 was fixed before each was run (first cell of the notebook).

## License

No license has been chosen yet. Please open an issue to ask before reusing the code or results. The images and annotations keep the license of LILA BC.
