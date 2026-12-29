# Scripts behind the redrawn figures and tables

These scripts drew the listed figures and tables for the final layout (Figures 2, 3, 4 and 10; Tables 1,
2 and 6; `patch_table_captions.py` corrected the captions of Tables 5, 7 and 13). They read the authors'
full-scale caches, which are not shipped, so they do not run as is here. Every number they plot is in
`../data/` (see `../README.md`). The `data/mini` pipeline (`bash ../../scripts/run_all.sh`) reproduces
the underlying analyses end to end at reduced scale.
