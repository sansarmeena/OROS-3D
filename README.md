<div align="center">

# OROS-3D: Adapting a Forest Foundation Model to Sparse Airborne LiDAR on Steep Terrain

[![arXiv](https://img.shields.io/badge/arXiv-2612.50326-b31b1b.svg)](https://arxiv.org/abs/2612.50326)
[![Project Page](https://img.shields.io/badge/Project-Website-15803d.svg)](https://sansarmeena.github.io/OROS-3D)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Interactive%20Demo-ffd21e.svg)](https://huggingface.co/spaces/sansarmeena/OROS-3D)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Model%20Weights-blue.svg)](https://huggingface.co/sansarmeena/OROS-3D)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

**Sansar Raj Meena**<sup>1,2,3,\*</sup> &middot; **Ankit Singh**<sup>1</sup> &middot; **Athif Sayyaf**<sup>1</sup> &middot; **Saurabh Singh**<sup>1</sup> &middot; **Xiaochuan Tang**<sup>4</sup>

<sup>1</sup>National Institute of Oceanography and Applied Geophysics (OGS), Trieste, Italy<br/>
<sup>2</sup>Machine Intelligence and Slope Stability Laboratory (MISS-Lab), Dept. of Geosciences, University of Padova, Italy<br/>
<sup>3</sup>Center for Remote Sensing, Department of Earth and Environment, Boston University, USA<br/>
<sup>4</sup>State Key Laboratory of Geohazard Prevention and Geoenvironment Protection (SKLGP), Chengdu University of Technology, China

<img src="teaser.jpg" width="820" alt="Laser scan of a wooded mountain slope in Graubünden, Switzerland, with ground in orange and trees in blue"/>

<sub>One of the 12 test sites, in Graubünden, Switzerland (data: swisstopo). Colours are reference labels, not a prediction.</sub>

</div>

OROS-3D adapts [ForPT](https://github.com/prs-eth/ForPT), a model pretrained on forest laser scans, to sparse airborne scans of steep terrain. It needs no manual labels for this step. A fixed copy of ForPT sees the dense scan. A second copy usually sees the same place with many points removed or hidden, and learns to give the same output.

**The main finding:** further training on airborne data clearly lowers the error on steep ground in sparse scans, and ForPT's own training method already gives most of this gain.

## Main results

After the adaptation, every model was trained with the same 24 labelled tiles to separate ground from vegetation. We then compared the resulting terrain models at 12 test sites from surveys of six countries.

- **Steep slopes, very sparse scans:** at 4 points per m², the mean height error on slopes of 30° or more is **31.75 cm**. ForPT reaches 36.51 cm and MALiBU3D 37.71 cm. Thinning alone leaves 25.53 cm, even when every point is labelled correctly.
- **Sparse scans benefit most:** at 8 points per m² the gain over ForPT is less certain, and at full density it is small or absent (see Limits).
- **The simplest training goal is enough:** the full version also predicts the teacher's internal features (3D-JEPA) and the shape of the terrain. The simple version leaves both out and reaches 31.95 cm. A version with 3D-JEPA alone also showed no lasting advantage (63.1 cm at the new sites, against 62.2 cm for the simple version, ten runs).
- **Speed:** OROS-3D processes about twice as many points per second as MALiBU3D and needs less than a third of its GPU memory. ForPT shares this advantage, because the network is the same.

| Model | Full density ↓ | 8 points/m² ↓ | 4 points/m² ↓ | Ground overlap, 4 points/m² ↑ | Points per second ↑ | GPU memory ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Perfect labels* | *0.00* | *15.14* | *25.53* | *100.00 %* | – | – |
| Classical filter | 16.64 | 86.79 | 132.97 | 74.66 % | CPU | – |
| ForPT | 12.50 ± 0.93 | 26.55 ± 0.81 | 36.51 ± 0.38 | 88.43 ± 0.17 % | 837k | 1.15 GB |
| MALiBU3D | 15.25 ± 1.73 | 26.15 ± 1.07 | 37.71 ± 0.41 | 87.20 ± 0.13 % | 405k | 3.79 GB |
| **OROS-3D** (full version, `Full-24`) | 12.77 ± 3.39 | 21.42 ± 0.95 | 31.75 ± 0.50 | 89.55 ± 0.11 % | 904k | 1.15 GB |
| OROS-3D, simple version (`Simple-24`) | 13.03 ± 1.74 | 21.29 ± 0.79 | 31.95 ± 1.17 | 89.35 ± 0.17 % | 888k | 1.15 GB |
| Full version, 8 passes (`Full-8`) | 11.67 ± 0.59 | 21.16 ± 0.22 | 32.43 ± 0.62 | 89.34 ± 0.09 % | 868k | 1.15 GB |
| Simple version, 8 passes (`Simple-8`) | 11.68 ± 0.82 | 20.96 ± 0.46 | 31.62 ± 0.50 | 89.38 ± 0.24 % | 843k | 1.15 GB |

The first three columns give the root-mean-square height error in cm on slopes of 30° or more, against the terrain from the full-density scan. Ground overlap is the intersection over union of predicted and reference ground points on the same slopes. All networks were fine-tuned with thinned scans; ± is the spread of three fine-tuning runs. OROS-3D was trained for 24 passes through the data (epochs). A few sites where the classical filter fails dominate its mean; its median at 4 points/m² is 62.6 cm.

### Method or data?

To see how much of the gain is due to our method, we also trained ForPT for longer on the same 3,203 km² with its own method. We compared the models at 21 new sites in the French Alps and Corsica, drawn at random after OROS-3D had been trained, and at the first 12 sites.

| Error on steep ground, 4 points/m² | 21 new sites | First 12 sites |
| :--- | ---: | ---: |
| ForPT | 85.5 ± 4.3 cm | 38.1 cm |
| MALiBU3D | 75.2 ± 3.4 cm | 39.1 cm |
| ForPT, trained longer on our data | 66.1 ± 1.4 cm | 34.8 cm |
| **OROS-3D** | 61.5 ± 2.3 cm | 31.8 cm |
| *Perfect labels* | *48.3 cm* | *25.5 cm* |

Means of ten new fine-tuning runs, so the values for the first 12 sites differ slightly from those with three runs.

At the new sites, the longer training of ForPT gives about four fifths of the gain. OROS-3D is 4.6 cm better still, but a few difficult sites supply most of this difference. In our main test at the first 12 sites, the simple version was not shown to be better than the longer-trained ForPT (1.6 cm, p = 0.30). The result for OROS-3D is similar (2.0 cm, p = 0.09). This test used three fine-tuning runs, each scored ten times. The table shows ten other runs, so its differences are not the same. The simple version of OROS-3D was trained with one goal instead of three. **We therefore do not claim that our training method is better than that of ForPT.**

**Training data:** 3,203 km² of open airborne laser data with 70.1 billion points, from Slovenia (1,120 km²), Switzerland (1,049 km²) and France (1,034 km²: northern Brittany 658, south-west and western Pyrenees 370, Alps 6).

## Limits

- **Method or data?** Most of the gain comes from further training on airborne data. Whether our method adds something in very sparse scans is still open. The control is one training run, and it also lost accuracy on dense forest scans (74.8 % mean class overlap, against 81.6 % for ForPT), so it may not be the best that ForPT can reach.
- **Strength of the evidence.** At 4 points per m², the error is lower than that of ForPT at 11 of 12 test sites and lower than that of MALiBU3D at 10. Both gains are significant when all 15 comparisons of this model are counted (p = 0.034 and 0.027). They are not if the 15 earlier comparisons of the 8-pass model are added (p = 0.083 and 0.062). One site, in the French Pyrenees, supplies 43 % of the gain over ForPT. The median over the sites differs less (27.5 against 28.9 cm). We had already looked at these 12 sites while choosing settings. The 21 new sites do not have this weakness, but they all lie in one country. Each model was pretrained only once.
- **Denser scans.** At 8 points per m² the gain over ForPT is not significant at the first 12 sites with three runs (p = 0.22), but it is clear at the new sites (49.8 against 58.9 cm). At full density there is no gain at the first 12 sites. At the new sites OROS-3D reaches 29.1 cm and ForPT 31.9 cm, but MALiBU3D (26.6 cm) and the longer-trained ForPT (26.5 cm) are lower.
- **Dense forest scans.** When the network stays unchanged and only a new final layer is trained, ForPT is better on the forest benchmark FOR-instanceV2 (81.56 against 76.51 % mean class overlap).
- **Real sparse surveys.** The results above come from dense surveys that we thinned at random. After the preprint, we ran a first test on surveys that were really flown sparsely, at 30 sites. Below about 3 points per m², OROS-3D and both versions of ForPT failed in most cases (height error on steep slopes above 1.5 m, or too few ground points to measure it). MALiBU3D was much more reliable there. Almost all of these very sparse scans are in Aragon, Spain, and most are in dense forest. From 4 points per m² upwards, OROS-3D rarely failed.
- **Reference heights.** They come from the ground labels of the mapping agencies, not from independent field measurements.
- **Training area.** About a fifth of it is gently sloping land in Brittany. No test tile was used for training. However, 23 of the 24 labelled tiles used for fine-tuning lie directly beside tiles of the earlier unlabelled training. We could not check whether the original training data of ForPT and MALiBU3D include our test sites.
- **Repeated scoring.** Except for the main test against the longer-trained ForPT, every score is one pass with a random point order. Over ten passes the error is 31.82 cm for OROS-3D and 37.56 cm for ForPT. Over ten other random thinnings it is 31.30 and 36.89 cm.

## Weights

| File | Contents | Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `oros3d_jepa_3203km2_ep24_backbone.pth` | **OROS-3D**, the main model of the paper (`Full-24`), encoder only. Use this one | 50 MB | `e98b786f203d6b658ca37912c69bb934bdc2242cc2014da0da4a5e3af288532f` |
| `oros3d_jepa_3203km2_ep8_backbone.pth` | The 8-pass model (`Full-8`), encoder only | 50 MB | `52d296d06cc0cdb9b566fb7555d233400ea3a204064db7104defbeaa140d67d1` |
| `oros3d_jepa_3203km2_ep8.pth` | The 8-pass model, full training state: student, fixed teacher, training heads, optimizer | 365 MB | `3cd732933a3dd89b9f63c6eaf5fb42830ac8a57ba6e6fcee805cc09b4702dbdb` |

These files do not separate ground from vegetation yet. They first need fine-tuning with a few labelled scans. For dense forest scans, use ForPT if you do not fine-tune the whole network (see Limits).

```bash
git clone https://github.com/sansarmeena/OROS-3D
cd OROS-3D
pip install -r requirements.txt
pip install -U huggingface_hub
hf download sansarmeena/OROS-3D oros3d_jepa_3203km2_ep24_backbone.pth --local-dir weights
python oros3d/infer.py --verify-weights weights/oros3d_jepa_3203km2_ep24_backbone.pth
```

The interactive demo runs in the [Hugging Face Space](https://huggingface.co/spaces/sansarmeena/OROS-3D).

## Training and evaluation code

`scripts/` holds the code used for the paper. Only machine paths and comments were changed. The configuration is that of the 8-epoch model. The 24-epoch models use the same file with `epoch=24` and `eval_epoch=24`, and the simple versions (`Simple-8`, `Simple-24`) set `jepa_loss_weight=0` and `geom_loss_weight=0`. It was run on Linux with 8 NVIDIA RTX PRO 6000 GPUs, and it has not been tested on other systems.

1. Install the [LitePT environment](https://github.com/prs-eth/LitePT#environment).
2. Set up the working folder. The scripts look for `$PROJ_ROOT/code`:

```bash
export PROJ_ROOT=$PWD
ln -s scripts code
git clone https://github.com/prs-eth/ForPT scripts/forpt_pkg
export PYTHONPATH=$PROJ_ROOT/code:$PROJ_ROOT/code/forpt_pkg
```

`scripts/torch_scatter_shim.py` can replace `torch_scatter` where no build exists: copy it as `torch_scatter.py` into the Python path. The MALiBU3D comparison also needs that package in `scripts/malibu3d_pkg`.

**Pretraining** (needs the corpus, about 420 GB, and the ForPT weights in `weights/forpt/epoch_30.pth`):

```bash
gunzip -k manifests/candidate_tiles_11505.jsonl.gz
python scripts/extract_oros3d_v2_crops.py --manifest manifests/candidate_tiles_11505.jsonl --out-root corpus --grid-n 6 --shard-idx 0 --num-shards 1
cp manifests/candidate_tiles_11505.jsonl corpus/oros3d_v2_ssl_tiles.jsonl
OROS_CORPUS_ROOT=corpus python scripts/index_oros3d_v2_crops.py
torchrun --standalone --nproc_per_node=8 scripts/run_debrispt_ddp.py --config-file configs/pretrain-oros3d-flagship.py
```

**ForPT trained longer on our data** (the control in the paper): the same launch with `scripts/recipe_ctl_run.py` and `configs/pretrain-continued-forpt.py`. It follows ForPT's published training code and settings, except for a smaller batch (64 instead of 128) and the 28 m window of our own runs. It also restores ForPT's optimizer state, so `weights/forpt/epoch_30.pth` must be the full ForPT training checkpoint.

**New test sites:** `scripts/build_newsites.py` cuts the new sites from open survey tiles by a fixed rule, without using any model. First set the environment variables `NEWCACHE` (output folder) and `TMPDIR` (temporary folder). `scripts/newsites.jsonl` is the randomly drawn candidate list. It also contains three sites in Saxony, which had to be dropped. The 21 remaining sites are all in France (IGN data), and `manifests/new_sites_84_windows.csv` lists their windows.

**Fine-tuning and terrain evaluation** (needs the prepared labelled tiles, which are listed in `manifests/` but not included):

```bash
python scripts/run_als_transfer_12c.py --exp-name oros_s42 --weight weights/oros3d_jepa_3203km2_ep24_backbone.pth \
  --mode finetune --epochs 40 --backbone-lr 0.0002 --head-lr 0.002 --seed 42 --eval-thin-seed 42 --train-sparse-aug --out-dir runs
python scripts/eval_dtm_fixedref_v2.py --mode single_litept --name oros_s42 \
  --ckpt runs/oros_s42/model_best.pth --thin-seed 42 --out-json runs/oros_s42/dtm.json
```

The table values are means over seeds 42, 123 and 777, so repeat the fine-tuning with `--seed 123` and `--seed 777`, each under its own `--exp-name`, and score each run. `--thin-seed` and `--eval-thin-seed` stay at 42. The thinning during fine-tuning (`sparse_thin_aug.py`) and the 44 m pre-crop in `oros3d_v2_ssl.py` are not seeded, so a rerun will not match to the last digit.

In the results files, the full versions are called `OROS-JEPA` and the simple versions `OROS-Proto`. `scripts/results_12sites.json` holds the terrain results of the full-scale models and baselines per test site, with the tests. `scripts/results_newsites.json` holds the ten fine-tuning runs of six models at the 21 new sites and the first 12 sites. The weights of the longer-trained ForPT and of the version with 3D-JEPA alone are not part of this release. `scripts/master_metrics_v2.json` is the older file with the 8-epoch model, the 40 km² experiments and FOR-instanceV2. `manifests/` lists the training, fine-tuning and test tiles.

## Citation

```bibtex
@article{meena2026oros3d,
  title   = {{OROS-3D}: Adapting a Forest Foundation Model to Sparse Airborne {LiDAR} on Steep Terrain},
  author  = {Meena, Sansar Raj and Singh, Ankit and Sayyaf, Athif and Singh, Saurabh and Tang, Xiaochuan},
  journal = {arXiv preprint arXiv:2612.50326},
  year    = {2026}
}
```

## Licence and acknowledgements

Apache 2.0. The weights and code build on ForPT (MIT); see [NOTICE](NOTICE).

Supported by the Italian Ministry of University and Research (MUR) through the **NATURA** project, FIS3 Starting Grant, grant no. `FIS-2024-07495`, at OGS. Computing: University of Padova HPC cluster. Open LiDAR data: swisstopo, IGN France, GURS Slovenia, GeoBasis NRW, GeoSN Saxony, GUGiK Poland, OpenTopography and LINZ New Zealand.
