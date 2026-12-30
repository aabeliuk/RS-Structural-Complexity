# Data

The raw datasets are not part of this repository (`dataset/` is git-ignored). This file describes what the experiments expect and how to rebuild the samples.

## Format and location

Each dataset is a RecBole atomic file at `dataset/<name>/<name>.inter`: tab-separated, with typed column headers such as `user_id:token`. Column renaming is handled by `load_inter_file` in `run_experiments.py` and by `RENAME` in `exp1_study.py`.

## Source

The files are in RecBole format. A catalogue of the public sources and conversion tools is at https://github.com/RUCAIBox/RecSysDatasets. The exact copies used are the ones on the project server; public downloads may be a different version. On 2026-12-05 the RecBole download server returned HTTP 403, so the added datasets were taken from the copies already on the server (see the amendment in `EXP1_DESIGN.md`).

Check the license and terms of each original source before redistributing any file.

## Datasets used (30)

Counts come from `results/exp1_study/sizes.csv`.

### Main set (20)

| Dataset | Rows (deduplicated) | Users | Items | Rows after 5-core | Timestamps | Ratings |
|---|---:|---:|---:|---:|---|---|
| Amazon_Books | 29,139,329 | 10,297,355 | 4,446,065 | 9,488,297 | yes | yes |
| Amazon_Grocery_and_Gourmet_Food | 14,081,170 | 7,034,393 | 603,182 | 3,948,741 | yes | yes |
| Amazon_Movies_and_TV | 17,158,519 | 6,503,429 | 747,764 | 7,441,129 | yes | yes |
| anime | 7,813,730 | 73,515 | 11,200 | 7,793,919 | no | yes |
| BeerAdvocate | 1,571,808 | 33,388 | 66,055 | 1,461,753 | yes | no |
| Behance | 1,000,000 | 63,497 | 178,788 | 687,070 | yes | no |
| book-crossing | 1,149,780 | 105,283 | 340,556 | 585,579 | no | yes |
| DianPing | 3,293,893 | 412,216 | 213,241 | 2,590,265 | yes | yes |
| Food | 1,132,367 | 226,570 | 231,637 | 555,618 | yes | yes |
| GoodReads | 228,648,342 | 876,145 | 2,360,650 | 226,822,545 | no | yes |
| lastfm | 92,834 | 1,892 | 17,632 | 71,355 | no | no |
| ml-1m | 1,000,209 | 6,040 | 3,706 | 999,611 | yes | yes |
| netflix | 100,480,507 | 480,189 | 17,770 | 100,461,928 | yes | yes |
| pinterest | 1,408,394 | 55,187 | 9,911 | 1,407,635 | no | no |
| RateBeer | 2,855,232 | 29,265 | 110,369 | 2,713,208 | yes | no |
| RentTheRunway | 192,198 | 105,508 | 5,850 | 42,380 | yes | yes |
| steam | 3,027,515 | 2,567,538 | 14,430 | 312,642 | yes | no |
| Twitch-100k | 3,051,732 | 100,000 | 739,991 | 2,089,742 | yes | no |
| yahoo-music | 115,579,440 | 1,948,882 | 98,213 | 114,687,883 | no | yes |
| yelp2022 | 6,745,760 | 1,987,929 | 150,346 | 3,999,684 | yes | yes |

### Added set (10)

| Dataset | Rows (deduplicated) | Users | Items | Rows after 5-core | Timestamps | Ratings |
|---|---:|---:|---:|---:|---|---|
| Alibaba-iFashion | 191,394,393 | 3,569,112 | 4,463,302 | 187,111,078 | no | no |
| Amazon_Clothing_Shoes_and_Jewelry | 65,179,586 | 22,553,370 | 7,216,886 | 23,102,537 | yes | yes |
| Amazon_Electronics | 43,365,426 | 18,286,191 | 1,609,860 | 15,473,536 | yes | yes |
| foursquare_TKY | 211,955 | 2,293 | 61,858 | 128,530 | yes | no |
| gowalla | 3,981,334 | 107,092 | 1,280,969 | 2,018,421 | yes | no |
| KGRec-music | 751,531 | 5,199 | 8,640 | 751,531 | no | no |
| mind | 234,468 | 50,000 | 7,713 | 153,802 | yes | no |
| retailrocket-view | 2,132,127 | 1,404,179 | 234,838 | 240,938 | yes | no |
| ta-feng | 743,228 | 32,266 | 23,812 | 709,356 | yes | no |
| tmall-buy | 7,592,214 | 885,759 | 1,144,124 | 4,985,558 | yes | no |

For MIND only clicked impressions (`label = 1`) are interactions.

### Also processed and left out of the 30 (7)

Amazon_Digital_Music, Amazon_Health_and_Personal_Care, douban, epinions, jester, KDD2010-algebra2006_2007, ModCloth. See `EXP1_DESIGN.md` and `EXP1_DEVIATIONS.md` for the exclusion rule.

## Rebuilding the samples

```bash
python exp1_study.py build               # all datasets
python exp1_study.py build ml-1m lastfm  # selected datasets
```

Run this in a fresh clone: it writes to `results/exp1_study/`, which holds versioned result files.

The procedure is: drop duplicate (user, item) pairs, apply the 5-core filter, sample users with their complete histories up to about 400k interactions (seeds 0, 1, 2), then split each user 80/10/10 by time (seeded random order when there are no timestamps). The splits are saved to `results/exp1_study/splits/<instance>.pkl` and are not versioned. Later experiments read them from there.

## Verifying your files

On the server, from the repository root:

```bash
sha256sum dataset/*/*.inter > data_checksums.sha256
pip freeze > requirements-lock.txt
```

With `data_checksums.sha256` in the repository, check a local copy with:

```bash
sha256sum -c data_checksums.sha256
```
