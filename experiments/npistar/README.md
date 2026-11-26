# Backbone n→π\* interactions with MIQA

Scripts, inputs and processed results of the n→π\* study (Fig. 8, Tables 1–2,
Supplementary Figs. S1–S5). The reusable code (MIQA inference, contact extraction,
structure preparation, UMA optimization and MD) is part of the package in
`src/fairchem/core/calculate/` and `src/fairchem/core/scripts/npistar_*.py`; this
folder holds everything specific to the study.

## Layout

```
experiments/npistar/
├── README.md
├── environment/          miqa.yml (MIQA, UMA, ASE, Open Babel), prep.yml (RDKit, OpenMM, gemmi, DSSP, analysis)
├── common/               paths.py, plot_style.py, partial_correlation.py, validation_series.py
├── data/                 inputs, one folder per experiment, each with structures.csv
├── pipeline/             one folder per experiment: run.sh, SLURM job files, analysis scripts
│   ├── env.sh.example    paths of the repository, the work directory and the two pythons
│   ├── common.sh         shared shell setup
│   ├── run_analysis.sh   all analysis steps (intermediates -> results/ -> figures)
│   └── list_input_structures.py
├── results/              processed tables the figures and tables are made from
└── figures/              figure scripts, run.sh, output/ (figures, Source Data, tables, structures)
```

Large intermediates (downloads, UMA minima, MD snapshots, prepared proteins, per-residue
MIQA tables) live under `$NPISTAR_WORK` and are deposited on Zenodo (see below).

## Figures and tables

| Item | Script | Reads | Pipeline |
|---|---|---|---|
| Table 1 | `pipeline/01_validation/table1_validation.py` | `results/01_validation/contacts_unconditioned.csv` | 01 |
| Fig. 8a, d (structures) | `figures/export_structures.py` | UMA minima, prepared crambin (`$NPISTAR_WORK`) | 03, 05 |
| Fig. 8b | `figures/figure_main.py` | `results/02_nbo_calibration/nbo_vs_miqa_conditioned.csv`, `results/03_model_compounds/dependent_correlations.csv` | 02, 03 |
| Fig. 8c | `figures/figure_main.py` | `results/03_model_compounds/dependent_correlations.csv` | 03 |
| Fig. 8e, f | `figures/figure_main.py` | `results/05_proteins/residue_contacts.csv.gz` | 05 |
| Table 2 | `figures/figure_main.py` | `results/03_model_compounds/{dependent_correlations,fragment_charges}.csv` | 03 |
| Suppl. Fig. S1 (thioamides, contact atoms) | `figures/figure_si_thioamides.py` | `results/03_model_compounds/*` | 03 |
| Suppl. Fig. S2 (partial correlation) | `figures/figure_si_partial.py` | `results/02_nbo_calibration/nbo_vs_miqa_conditioned.csv` | 02 |
| Suppl. Fig. S3 (within-series changes) | `figures/figure_si_series.py` | `results/01_validation/contacts_unconditioned.csv` | 01 |
| Suppl. Fig. S4 (pyramidalization, ¹³C′ shifts) | `figures/figure_si_nulls.py` | `results/05_proteins/*` | 05 |
| Suppl. Fig. S5 (collagen) | `figures/figure_si_collagen.py` | `results/06_collagen/variants_summary.csv` | 06 |
| Explicit water (not in the paper) | `pipeline/04_explicit_water/explicit_water.py` | `$NPISTAR_WORK/phase2_solv/miqa/` | 04 |

All outputs go to `figures/output/` (PDF/PNG, `source_data/` per panel, `tables/`,
`structures/`).

## Reproducing

```bash
cp pipeline/env.sh.example pipeline/env.sh   # adapt the paths
source pipeline/env.sh
```

1. **Figures and tables only** (minutes, repository only): `figures/run.sh`.
2. **Analysis from the intermediates** (Zenodo deposit unpacked to `$NPISTAR_WORK`):
   `pipeline/run_analysis.sh`.
3. **Everything from scratch** (SLURM, several days of CPU time): the sections'
   `run.sh` in the order 01, 02, 03, 04, 05, 06, then `pipeline/run_analysis.sh`.
   Each `run.sh` submits its jobs with `sbatch --wait`; logs go to `$NPISTAR_WORK/logs`.
   Section 01 also needs the MIQA training data (`$NPISTAR_IQA_DATA`). The paper
   models are the four runs of `src/fairchem/core/calculate/paper_models.py`;
   `$MIQA_CHECKPOINT_DIR` is the folder that holds their run directories.

| Section | Compute | Analysis output |
|---|---|---|
| 01 validation | MIQA vs DFT-IQA on held-out carbonyl pairs; split-leakage check | Table 1, Suppl. Fig. S3 |
| 02 NBO calibration | NBO E(2) (M06-2X/jun-cc-pVDZ, Gaussian 16) and MIQA on the 70 Bartlett fragments | Fig. 8b, Suppl. Fig. S2 |
| 03 model compounds | RDKit conformers → UMA minima → MIQA (114 compounds) | Fig. 8c, Table 2, Suppl. Fig. S1 |
| 04 explicit water | UMA MD of 402 states in TIP3P droplets → MIQA | not in the paper; code and result table kept |
| 05 proteins | PDB ≤ 1 Å → selection → preparation → whole-protein MIQA; DSSP; BMRB | Fig. 8d–f, Suppl. Fig. S4 |
| 06 collagen | 14 crystal structures; 15 variants × 4 puckers relaxed with UMA → MIQA | Suppl. Fig. S5 |
| 07 DFT validation | planned DFT-IQA batches D1–D9 (`pipeline/07_dft_validation/README.md`) | – |

## Input data and their sources

Every experiment folder in `data/` has a `structures.csv` listing each input structure
with its name, source (PDB ID, publication or how it was built) and the measured value
it is compared with.

| File | Content | Source |
|---|---|---|
| `data/validation/structures.csv` | 524 held-out test molecules, 57 peptide conformers (file, dataset, formula) | MIQA data set: sum-formula test split; 5smallPeptides (in no split of the paper models): Valdes, H.; Pluháčková, K.; Pitonák, M.; Řezáč, J.; Hobza, P. *Phys. Chem. Chem. Phys.* **2008**, 10, 2747–2757 |
| `data/nbo/bartlett2013_fragments/*.xyz` | 73 Asn n→π\* fragments (Cartesian coordinates converted from the Z-matrices of the SI Gaussian inputs) | Bartlett, G. J.; Newberry, R. W.; VanVeller, B.; Raines, R. T.; Woolfson, D. N. *J. Am. Chem. Soc.* **2013**, 135, 18682–18688, doi:10.1021/ja4106122 (SI 2, 3) |
| `data/nbo/bartlett2013_geometry.csv` | fragment list: PDB entry, chain, Asn residue, local/non-local set, O···C distance | same, SI 4 (.xls), via `pipeline/02_nbo_calibration/extract_bartlett_geometry.py` |
| `data/nbo/m062x_inputs/*.gjf` | Gaussian 16 inputs of 70 fragments: M06-2X/jun-cc-pVDZ SCF with WFX output, then NBO 3.1 with the published keylist | own, from the SI Gaussian inputs via `pipeline/02_nbo_calibration/prepare_nbo_inputs.py` |
| `data/nbo/nbo_e2_m062x.csv` | NBO E(2) n→π\* (Asn O lone pairs → π\*(C′=O), summed) at M06-2X/jun-cc-pVDZ, with the donor O and acceptor C indices | own, via `pipeline/02_nbo_calibration/extract_nbo_e2.py` |
| `data/model_compounds/molecules.csv` | 52 compounds: SMILES template, stereo, charge, series | own selection |
| `data/model_compounds/k_trans_cis.csv` | K_trans/cis of acids, carboxylates and methyl esters with solvent, source and, for the esters, the primary source (`primary_source`) | Kubyshkin, V.; Durkin, P.; Budisa, N. *New J. Chem.* **2016**, 40, 5209–5220, doi:10.1039/C5NJ03611A (Table 2; water, 298 K). Its ester values come from Renner, C.; Alefelder, S.; Bae, J. H.; Budisa, N.; Huber, R.; Moroder, L. *Angew. Chem. Int. Ed.* **2001**, 40, 923–925 (Pro, Flp, flp, F₂Pro), Shoulders & Raines 2009 (Hyp, hyp, Mep, mep) and Kubyshkin, V. et al. *Org. Biomol. Chem.* **2015**, 13, 3171–3181 / Kubyshkin, V.; Budisa, N. *Beilstein J. Org. Chem.* **2016**, 12, 589–593 (TfmPro). Ac-(4R)-Mop-OMe: Kotch, F. W.; Guzei, I. A.; Raines, R. T. *J. Am. Chem. Soc.* **2008**, 130, 2952–2953, doi:10.1021/ja800225k (94:6 D₂O/CD₃OD). Dioxane rows (DeRider 2002) are not used. |
| (in `trans_minus_cis_esters_amides.py`) | K_trans/cis of Newberry compounds 1–6 (D₂O) | Newberry, R. W.; VanVeller, B.; Guzei, I. A.; Raines, R. T. *J. Am. Chem. Soc.* **2013**, 135, 7843–7846, doi:10.1021/ja4033583 |
| `data/model_compounds/pandey_models.csv` | 62 4-substituted prolines as Ac-Xaa-OMe models, K_trans/cis of Ac-TYXN-NH₂ in the series column | Pandey, A. K.; Naduthambi, D.; Thomas, K. M.; Zondlo, N. J. *J. Am. Chem. Soc.* **2013**, 135, 4333–4363, doi:10.1021/ja3109664 |
| `data/water/water_box_tip3p.pdb` | equilibrated TIP3P box | OpenMM 8.6.1 (`openmm/app/data/tip3p.pdb`) |
| `data/proteins/protein_set.csv`, `structures.csv` | 357 selected entries (353 analysed) with resolution, R_free, refinement program, cluster, title, BMRB entry | RCSB PDB (Berman, H. M. et al. *Acta Crystallogr. D* **2002**, 58, 899–907); RCSB 30 % sequence clusters; BMRB (Hoch, J. C. et al. *Nucleic Acids Res.* **2023**, 51, D368–D376, doi:10.1093/nar/gkac1050); crambin 1EJG (Fig. 8d): Jelsch, C. et al. *Proc. Natl. Acad. Sci. USA* **2000**, 97, 3171–3176, doi:10.1073/pnas.97.7.3171 |
| `data/collagen/structures.csv` | 14 crystal structures (PDB ID, title, primary citation DOI), 15 designed variants, (4R)-Clp monomer | RCSB PDB; primary citations as listed |
| `data/collagen/tm_shoulders_raines_2009.csv` | T_m of the (Xaa-Yaa-Gly)₁₀ peptides; whether a variant forms a triple helix | Shoulders, M. D.; Raines, R. T. *Annu. Rev. Biochem.* **2009**, 78, 929–958, doi:10.1146/annurev.biochem.77.032207.120833 (Table 2) |
| `data/collagen/variants.txt`, `clp_monomer.csv` | variant codes (Xaa, Yaa), Clp monomer SMILES | own |

Other tools: RDKit (ETKDGv3: Wang, S. et al. *J. Chem. Inf. Model.* **2020**, 60, 2044–2058;
MMFF94: Halgren, T. A. *J. Comput. Chem.* **1996**, 17, 490–519); UMA-s-1p1 (Wood, B. M. et al.,
arXiv:2506.23971; OMol25: Levine, D. S. et al., arXiv:2505.08762); ASE (Hjorth Larsen, A. et al.
*J. Phys. Condens. Matter* **2017**, 29, 273002) with L-BFGS (Liu, D. C.; Nocedal, J. *Math. Program.*
**1989**, 45, 503–528); PDBFixer/OpenMM with Amber14 (ff14SB: Maier, J. A. et al. *J. Chem. Theory
Comput.* **2015**, 11, 3696–3713); gemmi; Gaussian 16 with NBO 3.1 (E(2): Reed, A. E.; Curtiss, L. A.;
Weinhold, F. *Chem. Rev.* **1988**, 88, 899–926); DSSP 4 (mkdssp 4.6.1; Kabsch, W.; Sander, C.
*Biopolymers* **1983**, 22, 2577–2637); Open Babel (O'Boyle, N. M. et al. *J. Cheminform.* **2011**,
3, 33). n→π\* geometry (d ≤ 3.22 Å, 99° ≤ θ ≤ 119°): Bartlett, G. J.; Choudhary, A.; Raines, R. T.;
Woolfson, D. N. *Nat. Chem. Biol.* **2010**, 6, 615–620.

Supplementary data: `python pipeline/package_si_inputs.py <out.zip>` packs `data/` into
one folder per experiment with a README naming the experiment and its sources.

The K values were transcribed by hand from the papers; check them against the sources
before publication. Literature PDFs and SI files are not redistributed (they live in
`$NPISTAR_WORK/literature/`).

## Intermediates under `$NPISTAR_WORK` (Zenodo deposit, `pipeline/package_zenodo.py`)

| Path | Content | Size |
|---|---|---|
| `pdb_subA/` | mmCIF of all X-ray entries ≤ 1 Å, metadata, RCSB clusters (re-downloadable) | 0.6 GB |
| `bmrb/` | BMRB matches and shift lists (re-downloadable) | 0.15 GB |
| `results/contact_validation/` | MIQA vs DFT-IQA per pair, both charge models (shards) | 3 MB |
| `nbo_m062x/` | Gaussian 16 logs (NBO E(2) tables) and WFX files of the 70 Bartlett fragments | 0.5 GB |
| `results/bartlett/` | MIQA contacts of the Bartlett fragments | 0.1 MB |
| `phase2/`, `phase2b/` | starting conformers, UMA minima (`minima/`), MIQA (`miqa_units/`) | 16 MB |
| `phase3/` | prepared proteins, per-protein MIQA contacts, DSSP/B-factor annotations, `contacts_annotated.csv`, BMRB-matched shifts | 0.39 GB |
| `phase4/` | prepared crystals, crystal contacts, relaxed variants and their contacts, Clp monomer minima | 31 MB |

Internal folder names (`phase2`, `phase2b`, `phase2_solv`, `phase3`, `phase4`)
correspond to sections 03, 03 (Pandey), 04, 05 and 06.

## Notes

- Fig. 8b uses 70 of the 73 Bartlett fragments. Three SI inputs are broken and were not
  run: `1w6s_356_386` (duplicated methyl C, doublet), `3fzeA_708_617` (CH2 radical cap,
  doublet), `3kma_75_102` (`Pop=NBORead` without a keylist). The NBO E(2) are our
  M06-2X/jun-cc-pVDZ values, not the published B3LYP/6-311++G(2d,p) ones.
- Protein preparation failed for 3EA6, 1V0L and 1MN8 (`$NPISTAR_WORK/phase3/prepare_failed.txt`).
- The bootstrap uses one random generator per test, seeded by the test's identity, so the
  intervals do not depend on which other tests are run.
- Model compounds use the total-charge-conditioned charge model; proteins, collagen,
  explicit water and Table 1 the unconditioned one.
