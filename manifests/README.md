# Data manifests

| File | Contents |
| :--- | :--- |
| `pretraining_tiles_9005.csv` | The 9,005 source tiles, with download URL, slope, density and number of 100 x 100 m blocks used |
| `crop_index_v2.json.gz` | The exact index of 320,327 training blocks read by the training run |
| `candidate_tiles_11505.jsonl.gz` | The original candidate list. Its 2,500 Spanish (Galicia) tiles gave no blocks and were not used |
| `finetune_tiles_24.json` | The 24 labelled tiles used for fine-tuning |
| `test_tiles_78.jsonl` | The 78 tiles of the 12 test sites |
| `test_sites.csv` | Real location of the 48 test windows at the first 12 sites. The steep-slope error uses 41 of them; the other seven have too little steep ground. The site codes in the data are historical and some name the wrong place (for example `SI_JulianAlps` is central Slovenia); use the coordinates |
| `new_sites_84_windows.csv` | The 84 windows (four per site) of the 21 new test sites, with download URL. Each window is the central 120 x 120 m of its 1 km tile; the coordinates are nominal tile centres in Lambert-93 |

## Where the pretraining blocks are

| Area | Tiles | Blocks | km2 | Share |
| :--- | ---: | ---: | ---: | ---: |
| Slovenia | 3,116 | 112,045 | 1,120 | 35.0 % |
| Switzerland | 2,922 | 104,930 | 1,049 | 32.8 % |
| France, northern Brittany | 1,905 | 65,778 | 658 | 20.5 % |
| France, south-west and western Pyrenees | 1,046 | 36,998 | 370 | 11.6 % |
| France, Alps | 16 | 576 | 6 | 0.2 % |

One Brittany tile gave no blocks. The Brittany tiles are mostly gentle terrain (in a typical tile, 90 % of the terrain is flatter than 8.5 degrees).
Of the 24 fine-tuning tiles, 3 are in Brittany and 4 in south-west France or the western Pyrenees. None is a pretraining tile, but 23 of the 24 lie directly next to one.

## SHA-256 (of the uncompressed files)

- `crop_index_v2.json`: `4ff6b2741c72ef1e1a1dac74a30fff81cf75b2d248a3c2805ec7ffca27403f8c`
- `candidate_tiles_11505.jsonl`: `9c1986d6514f489e204123ada9ef697814d1c1a9309daf475d84cd2a601001ca`
