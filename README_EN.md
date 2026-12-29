# How much background should a camera-trap crop keep?

*Tiếng Việt, chi tiết hơn: [README.md](README.md)*

Code, crop lists and predictions for **"How Much Background Should a Camera-Trap Crop Keep? Evidence from New Camera Sites in Two Collections"**.

**Authors:** Nguyen Ngoc Anh¹, Tran Van Triet¹, Huynh Phuong Linh², Huynh Huu Hung¹

¹ The University of Danang - University of Science and Technology · ² Vietnam National University Ho Chi Minh City - Ho Chi Minh City University of Technology

![Crops at four widths](5_hinh/fig1_windows.png)

## Main results

- At a 224-pixel input, padding by 100% instead of 15% cost DINOv2 and ResNet-50 networks 2.75 to 5.51 points at 53 new Caltech sites, with ten training sites.
- With about 66 training sites, three frozen networks still lost 1.94 to 3.58 points at the same sites, clearly, and BioCLIP 2 still gained. All 100 random sets of ten training sites gave a loss with the three, but its size depended on the set. The original ten gave a larger loss than most.
- For the two DINOv2 models examined, it came mainly from the smaller size of the animal in the input, not from lost detail. Enlarging the 224-pixel crop to 518 pixels, which adds no detail, gained 4.42 (ViT-B) and 7.13 points (ViT-S). Real detail added nothing clear. ResNet-50 did not benefit: enlarging cost it 4.22 points.
- In Snapshot Serengeti there was no clear average loss, and six of nine networks were clearly better at 100%. Small animals gained from wide crops; some larger ones lost.
- The best width depends on network, collection and animal size. Test it on left-out sites. Otherwise, 10 to 25% performed similarly, each about one point below the best width on average.

## What is here

| Folder | Content |
|---|---|
| `1_notebook/` | Nine Kaggle notebooks (2 × T4; there is no run 8): download, cropping, feature extraction, linear heads, fine-tuning |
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

Both end with `ĐẠT` ("passed"). The six result tables are in [`3_phan_tich/bang_trong_bai.md`](3_phan_tich/bang_trong_bai.md).

## Reading the prediction files

File names follow `<set>_<network>_<crop>.npy`; rows are runs, columns are crops in the order of the list, values are indices into the sorted class list.

- **Sets:** `pred`, `pred2` CCT20 test crops; `p5`–`p7`, `p9`, `p10` TRANS Test; `moi`, `m5`–`m7`, `m9`, `m10` new Caltech sites; `t10r` 100 random sets of ten training sites (5,057 crops at 42 fixed test sites), `t10c` five five-fold splits of 83 Caltech sites (sites and splits in `vt_chia.json`, 12 classes); `e5`–`e7`, `e9` Serengeti test sites; `u5`, `v5` MegaDetector boxes; `b7` one training site left out at a time; `s7` training images reduced like the test images.
- **Networks:** `b`, `s`, `v` DINOv2 ViT-B, ViT-S, ViT-L; `r` ResNet-50; `l` CLIP ViT-L/14; `c` BioCLIP 2; `x`, `y`, `z` ViT-B, ViT-S and ResNet-50 with 518-pixel inputs. Fine-tuned networks are in `ft_*.npz` (one width) and `ng_*.npz` (random widths).
- **Crops:** `p0`–`p100` padding; `d*` 15% window at reduced detail; `k*` gray outside the 15% window; `m100` blurred outside it; `h100` the 100% window at 224 pixels, enlarged to 518 without new detail; `n100`, `s100`, `t100` background from another image; `q15`, `q100` square windows; `full` whole frame.

![Crop types](5_hinh/mau_kieu_cat.png)

## Hypotheses

H3 to H6 were confirmed; H1, H2 and H7 were not. The hypotheses were not registered publicly before the runs, so readers cannot verify the dates. The comparisons with 518-pixel inputs and with other training sites (runs 9 and 10 included) are exploratory; how to read runs 9 and 10 was fixed before each was run (first cell of the notebook).

## License

No license has been chosen yet. Please open an issue to ask before reusing the code or results. The images and annotations keep the license of LILA BC.
