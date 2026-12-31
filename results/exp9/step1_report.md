lastfm: PureSVD k = 50 test NDCG@10 0.1649; best k (valid) puresvd|20; stored: EASE 0.2281, ItemKNN 0.2173, best of 15 0.2336 (SGL), most-popular 0.0653
ml-1m: PureSVD k = 50 test NDCG@10 0.0723; best k (valid) puresvd|20; stored: EASE 0.0816, ItemKNN 0.0713, best of 15 0.0816 (EASE), most-popular 0.0626
| dataset   |   draw | k            | score                       |      new |   stored | source   |   abs_diff |
|:----------|-------:|:-------------|:----------------------------|---------:|---------:|:---------|-----------:|
| lastfm    |      0 | 50           | (b) uncorrected             | 0.092671 | 0.092671 | csweep   |   0.000000 |
| lastfm    |      0 | 50           | (c) corrected               | 0.094712 | 0.094712 | csweep   |   0.000000 |
| lastfm    |      0 | 50           | (d) correction-only         | 0.111036 | 0.111036 | ksweep   |   0.000000 |
| lastfm    |      0 | full         | (b) uncorrected             | 0.020915 | 0.007992 | csweep   |   0.012923 |
| lastfm    |      0 | full         | (c) corrected               | 0.128720 | 0.128720 | csweep   |   0.000000 |
| lastfm    |      0 | full         | (d) correction-only         | 0.128720 | 0.128720 | ksweep   |   0.000000 |
| lastfm    |      0 | 50 in-stream | relocation off, corrected   | 0.093862 | 0.093862 | readouts |   0.000000 |
| lastfm    |      0 | 50 in-stream | relocation off, uncorrected | 0.090971 | 0.090971 | readouts |   0.000000 |
| lastfm    |      1 | 50           | (b) uncorrected             | 0.099983 | 0.099983 | csweep   |   0.000000 |
| lastfm    |      1 | 50           | (c) corrected               | 0.102704 | 0.102704 | csweep   |   0.000000 |
| lastfm    |      1 | 50           | (d) correction-only         | 0.121238 | 0.121238 | ksweep   |   0.000000 |
| lastfm    |      1 | full         | (b) uncorrected             | 0.018704 | 0.009522 | csweep   |   0.009182 |
| lastfm    |      1 | full         | (c) corrected               | 0.139262 | 0.139262 | csweep   |   0.000000 |
| lastfm    |      1 | full         | (d) correction-only         | 0.139262 | 0.139262 | ksweep   |   0.000000 |
| lastfm    |      1 | 50 in-stream | relocation off, corrected   | 0.098963 | 0.098963 | readouts |   0.000000 |
| lastfm    |      1 | 50 in-stream | relocation off, uncorrected | 0.096072 | 0.096072 | readouts |   0.000000 |
| lastfm    |      2 | 50           | (b) uncorrected             | 0.098283 | 0.098283 | csweep   |   0.000000 |
| lastfm    |      2 | 50           | (c) corrected               | 0.102874 | 0.102874 | csweep   |   0.000000 |
| lastfm    |      2 | 50           | (d) correction-only         | 0.124809 | 0.124809 | ksweep   |   0.000000 |
| lastfm    |      2 | full         | (b) uncorrected             | 0.022955 | 0.013093 | csweep   |   0.009862 |
| lastfm    |      2 | full         | (c) corrected               | 0.138582 | 0.138582 | csweep   |   0.000000 |
| lastfm    |      2 | full         | (d) correction-only         | 0.138582 | 0.138582 | ksweep   |   0.000000 |
| lastfm    |      2 | 50 in-stream | relocation off, corrected   | 0.104404 | 0.104404 | readouts |   0.000000 |
| lastfm    |      2 | 50 in-stream | relocation off, uncorrected | 0.100663 | 0.100663 | readouts |   0.000000 |
| ml-1m     |      0 | 50           | (b) uncorrected             | 0.234828 | 0.234828 | csweep   |   0.000000 |
| ml-1m     |      0 | 50           | (c) corrected               | 0.240261 | 0.240261 | csweep   |   0.000000 |
| ml-1m     |      0 | 50           | (d) correction-only         | 0.228310 | 0.228310 | ksweep   |   0.000000 |
| ml-1m     |      0 | full         | (b) uncorrected             | 0.050380 | 0.039578 | csweep   |   0.010802 |
| ml-1m     |      0 | full         | (c) corrected               | 0.241689 | 0.241689 | csweep   |   0.000000 |
| ml-1m     |      0 | full         | (d) correction-only         | 0.241689 | 0.241689 | ksweep   |   0.000000 |
| ml-1m     |      0 | 50 in-stream | relocation off, corrected   | 0.240137 | 0.240137 | readouts |   0.000000 |
| ml-1m     |      0 | 50 in-stream | relocation off, uncorrected | 0.236381 | 0.236381 | readouts |   0.000000 |
| ml-1m     |      1 | 50           | (b) uncorrected             | 0.237467 | 0.237467 | csweep   |   0.000000 |
| ml-1m     |      1 | 50           | (c) corrected               | 0.241378 | 0.241378 | csweep   |   0.000000 |
| ml-1m     |      1 | 50           | (d) correction-only         | 0.228155 | 0.228155 | ksweep   |   0.000000 |
| ml-1m     |      1 | full         | (b) uncorrected             | 0.052025 | 0.044172 | csweep   |   0.007853 |
| ml-1m     |      1 | full         | (c) corrected               | 0.245569 | 0.245569 | csweep   |   0.000000 |
| ml-1m     |      1 | full         | (d) correction-only         | 0.245569 | 0.245569 | ksweep   |   0.000000 |
| ml-1m     |      1 | 50 in-stream | relocation off, corrected   | 0.240788 | 0.240788 | readouts |   0.000000 |
| ml-1m     |      1 | 50 in-stream | relocation off, uncorrected | 0.236567 | 0.236567 | readouts |   0.000000 |
| ml-1m     |      2 | 50           | (b) uncorrected             | 0.237902 | 0.237902 | csweep   |   0.000000 |
| ml-1m     |      2 | 50           | (c) corrected               | 0.241844 | 0.241844 | csweep   |   0.000000 |
| ml-1m     |      2 | 50           | (d) correction-only         | 0.229427 | 0.229427 | ksweep   |   0.000000 |
| ml-1m     |      2 | full         | (b) uncorrected             | 0.049294 | 0.051405 | csweep   |   0.002111 |
| ml-1m     |      2 | full         | (c) corrected               | 0.246904 | 0.246904 | csweep   |   0.000000 |
| ml-1m     |      2 | 50 in-stream | relocation off, corrected   | 0.244544 | 0.244544 | readouts |   0.000000 |
| ml-1m     |      2 | 50 in-stream | relocation off, uncorrected | 0.240602 | 0.240602 | readouts |   0.000000 |

max |difference| = 1.29e-02 over 47 comparisons
