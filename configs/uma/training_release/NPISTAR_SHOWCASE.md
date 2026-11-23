# Showcase plan: is the backbone n→π* interaction delocalization or electrostatics?

Plan for the MIQA paper's main showcase. Data live in
`/data/horse/ws/maho053h-iqa-training/npistar/` (manifest: `npistar/README.md`).
Started 2026-11-20.

## The question

Adjacent backbone carbonyls sit in a Bürgi–Dunitz geometry (O(i−1)···C′(i) ≈ 3.0 Å,
angle ≈ 100–110°). Two explanations compete:

- **Delocalization (n→π*)**: an O(i−1) lone pair donates into π*(C′(i)=O(i)). Raines and
  coworkers (Choudhary 2009, Bartlett 2010, Newberry 2013/2014) estimate ≥0.27 kcal/mol
  per contact; about a quarter to a third of residues receive one.
- **Electrostatics (dipole–dipole)**: Worley 2012 (¹³C′ shifts), Kubyshkin 2016/2020 and
  Cockroft's balances (Muchowska 2020, fiSAPT) find that electrostatics dominate, with
  delocalization appearing only at short contacts. Popelier's REG-IQA study of the same
  balances (Falcioni 2024) finds electrostatics dominate at the atom level, but V_xc
  overtakes at the fragment level for one series.

IQA gives the competing explanations as separate numbers for each contact:

| Quantity | Explanation it tests |
|---|---|
| V_xc(O(i−1), C′(i)) and V_xc between the two C=O groups | delocalization |
| V_cl(O(i−1), C′(i)) = V_ne + V_en + V_nn + V_ee^C | electrostatics, incl. penetration |
| multipole energy from predicted q(A), µ(A) | pure dipole–dipole model |

What is new is the scale. DFT-IQA cannot reach whole proteins, but MIQA can, and the
paper reports these quantities for every residue of every sub-Å structure.

## Predictions to state before running

If n→π* is delocalization:
1. Within congeneric series, ΔG_trans/cis tracks ΔV_xc of the contact better than ΔV_cl
   or the multipole energy.
2. Carbonyl pyramidalization in sub-Å structures correlates with V_xc at fixed geometry,
   not with V_cl.
3. The C′(i) shift contains a V_xc contribution beyond dipole–dipole terms.

If it is electrostatics, each of these flips. Both outcomes are publishable.

## Caveats to design around

- **V_xc ≠ n→π\*.** O(i−1) and C′(i) are 1,5-related, so V_xc includes through-bond
  delocalization that has nothing to do with the contact. Report every V_xc relative to
  geometric controls:
  - the same pair outside the Bürgi–Dunitz cone (d > 3.4 Å or θ outside 95–125°)
  - cis-prolyl amides, where there is no contact
  - REG over the exo↔endo and trans↔cis paths
- **Atom vs fragment level.** Popelier's sign flip shows this matters. Report both the
  O···C′ pair and the C=O(i−1)···C=O(i) group interaction (IQF).
- **NBO E(2) and V_xc are different quantities.** Do not compare 0.27 kcal/mol with V_xc
  directly. Calibrate the two on small molecules where both are computed (NBO comes with
  the DFT-IQA batch).
- **Crystal refinement restraints flatten carbonyls.** Stratify the pyramidalization
  analysis by refinement program and use only structures without planarity restraints,
  or with loose ones (sub-Å SHELXL refinements). `metadata.jsonl` carries the software.
- **Hydrogen bonds to O(i) compete** (Bartlett 2013). Use H-bond energy as a covariate.
- **Gas phase vs solution.** K_trans/cis is measured in water. Compare within series
  (ΔΔG), and use the solvent-extrapolated E_exp of the Cockroft balances (SI Table S18).

## Phase 0 — infrastructure (GPU only, no AIMAll)

1. **Chained inference on arbitrary structures.**
   - `IQACalculator` passes only total charge and spin, while the paper models are
     q(A)-conditioned.
   - Pipeline: charge model → q(A) → run 6 subterms + dipole model.
   - Output per pair: E_inter, V_cl, V_xc. Output per atom: q, µ.
   - Fragment aggregation (IQF) over atom groups.
   - Long-range tail: the 6 Å graph is enough for the O(i−1)···C′(i) contact itself,
     but per-protein and fragment totals need the pairs beyond 6 Å. Add q_A·q_B/R from
     `modules/iqa_coulomb.py:point_charge_pair_energy`, which costs 0.31 eV per molecule
     on val without the tail (IQA_SUBTERMS_CX_2026-10.md).
2. **Carbonyl-contact extractor.** For each residue i:
   - geometry: d(O(i−1)···C′(i)), θ, φ/ψ, pucker
   - pyramidalization Δ of C′(i) (out-of-plane distance and angle)
   - H-bonds to O(i−1) and O(i)
   - the IQA quantities above, plus the multipole energy from q(A), µ(A)
3. **Accuracy proxy without AIMAll.** Take every val-set molecule that has an
   amide–amide contact in the window and report:
   - MAE and relative error of V_xc and V_cl on those pairs vs the DFT-IQA labels
   - error on Δ between contact and control geometries
   - Spearman ρ across the range

   **Go/no-go:** if ρ(V_xc) < 0.9 or the error is comparable to the effect size
   (≈0.3–1 kcal/mol), fine-tune on amide/peptide motifs before continuing.
4. **Applicability flag:**
   - spread of the 5 k-fold charge models
   - element and charge-state check per structure

## Phase 1 — external validation against published IQA (no AIMAll)

- **Popelier REG-IQA balances** (Falcioni 2024, SI tables). Rebuild the 1-X/2-Y balance
  conformers with UMA and compare MIQA's atom- and fragment-level V_cl/V_xc trends with
  their B3LYP-D3 numbers. Their level of theory is not ours, so compare trends and
  rankings, not absolute values.
- **Cockroft balances.**
  - Experimental ΔG_exp in 12 solvents (SI Table S16) and E_exp from the solvation-model
    fit (Table S18).
  - Crystal coordinates of 1-H and 1-Me are in the SI; build the rest.
  - Test: does E_exp follow V_cl or V_xc of the C=O···C=O contact across the series?
- **Newberry 2013 thioamides:** SI has Cartesian coordinates, and S is in our element
  set. Amide vs thioamide donors and acceptors test the claim that a larger dipole does
  not mean a stronger contact.

## Phase 2 — small molecules vs experiment

**Data**
- Pandey 2013 Ac-TYXN-NH2: 114 substituents + Pro; 81 neutral and in the element set.
- Pandey 2013 Ac-TAXN-NH2: 23 + Pro.
- Raines Ac-Xaa-OMe series (DeRider 2002, Kotch 2008, Shoulders 2008/2010; manual
  download).
- Jakobsche 2010 (n→π* vs n)(π repulsion, Table 1 extracted).
- Kubyshkin 2020 (4-F/4-CF3 prolines).

**Protocol**
- Build Ac-Xaa-NHMe (and the full TYXN/TAXN tetrapeptides for a subset).
- Enumerate trans/cis × exo/endo × ψ, optimize with UMA `omol`, and Boltzmann-weight.

**Test**
- Regress ΔG_trans/cis (ΔΔG vs Pro) on ΔV_xc, ΔV_cl and Δ(multipole) of the contact in
  the trans state.
- Use partial correlations, and leave-one-substituent-class-out validation (ethers,
  esters, sulfonates, thioethers, halogens).
- Separate the gauche/pucker effect: V_xc(X, Cδ/Cβ) for the substituent, and REG over
  exo↔endo.

**DFT-IQA batch, prepared now and run later on an AIMAll machine:** about 60 conformers
spanning the series, plus NBO E(2) for the V_xc ↔ E(2) calibration.

## Phase 3 — proteins (the main result)

**Set**
- `pdb_subA`: 1977 entries, 895 distinct sequences.
- Non-redundant subset: one entry per sequence cluster, best resolution, R_free filter.
  Match Newberry 2014's selection as a second set; their 192-structure list is in their
  SI, which we could not download.

**Preparation**
- Protein chains only, altloc A, strip ligands and ions.
- Keep waters that H-bond to the backbone.
- Add H at pH 7 with heavy atoms fixed and relax H only with UMA.
- Check elements and charge (q_total from titratable residues).
- Whole-protein inference if it fits in GPU memory; otherwise overlapping cut-outs with
  a margin beyond 6 Å.

**Analyses**
1. Distribution of the contact quantities per residue, by secondary structure (α, 3₁₀,
   PPII, β, coil).
2. Per-protein sum compared with the "up to ~9 kcal/mol per 100 residues" claim. Use the
   V_xc ↔ E(2) calibration from Phase 2 and report both quantities.
3. **Pyramidalization test:** Δ(C′) vs V_xc and vs V_cl, controlling for:
   - geometry (d, θ)
   - secondary structure
   - B-factor
   - H-bonding to O(i)
   - refinement program
4. **¹³C′ shift test** (Worley's observable): `bmrb/` has sequence-matched backbone
   shifts. Regress δC′ on V_xc, V_cl, multipole and standard secondary-structure terms.
   This directly checks the claim that "dipole–dipole explains the shielding".

**DFT-IQA batch (later):** capped dipeptide/tripeptide cut-outs from the proteins (about
100) that span the V_xc range and every secondary-structure class, to show MIQA holds in
the protein context.

## Phase 4 — collagen and fluoroprolines (secondary)

- **Crystal structures:**
  - PPG: 3AH9 (1.08 Å), 1K6F, 2CUO
  - POG: 4OY5 (0.89 Å), 3B0S, 1V4F/1V6Q/1V7H
  - Hyp variants: 1WZB, 3B2C, 1X1K, 2G66
  - No Flp/Clp collagen structure exists, so build (PFlpG)₁₀, (PClpG)₁₀ and
    (flpPG)₁₀ in silico from POG and relax with UMA.
- Report per-residue contact energies and interstrand Gly NH···O=C, compared with T_m
  (Shoulders & Raines 2009, Shoulders 2008). With 5–7 points this is a qualitative
  ranking.
- **Thioredoxin** Pro76 / (4R)-FPro76 / (4S)-FPro76 (4HU7/4HUA/4HU9) and sfGFP 4S-FPro
  (2Q6P): the same protein with a single proline swapped. Pro76 in thioredoxin is cis,
  which makes it a no-contact control.

## Status and results (2026-11-20)

### Infrastructure
- `calculate/iqa_pipeline.py`: chained charge → q(A) → run 6 + dipole inference on
  any structure.
  - Builds its own all-pairs radius graph, because `AtomicData.from_ase` needs pymatgen,
    which `conda_maxi` lacks.
  - Checked on the formaldehyde···formamide dimer: E_inter − (V_cl + V_xc) < 0.002
    kcal/mol; the predicted q(A) needs a shift of only 1e-4 e to sum to the total charge.
- `calculate/carbonyl_contacts.py`: carbonyl O(X)···C(Y)=O(Y) contacts with distance,
  θ and bond-graph separation.
- `calculate/paper_models.py`: paper checkpoints.
- Scripts:
  - `scripts/npistar_contact_validation.py` (labelled pkls vs DFT-IQA)
  - `scripts/npistar_predict_contacts.py` (xyz)
- **Compute.** The usual login node is barnard (CPU only); `sbatch` there rejects every
  GPU request, and alpha is not reachable from it. Small-system inference runs fine as
  barnard CPU array jobs (`npistar/jobs/*.sbatch`).

### Dipole convention (affects the paper's Methods)
- AIMAll Mu(A) = Mu_Intra(A) + Mu_Bond(A), and Σ_A Mu(A) = Σ_A q_A R_A + Mu_Intra(A)
  is the molecular dipole. Checked on a 5smallPeptides pkl to 1e-7.
- So the paper's µ = Σ µ(A) is correct for µ(A) = Mu(A). Define it explicitly in the
  Methods; the review comment about a missing q·R term does not apply.
- A point-multipole baseline needs Mu_Intra(A), which no model predicts yet (the
  `dipole_intra` head is commented out in the configs). `multipole_pair_energy`
  requires Mu_Intra explicitly.
- **Decision (2026-11-20):** postponed while alpha is unreachable; use point
  charges only for now.

### Go/no-go (Phase 0.3): passed for V_xc
- **Data:** held-out sum-formula test split (781 molecules with ≥2 carbonyls) plus
  5smallPeptides (57). Inputs are positions only, with predicted charges, as on new
  structures. Results: `npistar/results/contact_validation/`.
- **Through-space O(X)···C(Y), 2.7–3.3 Å, ≥4 bonds apart or intermolecular**
  (n = 221; DFT V_xc median −1.27 kcal/mol): V_xc MAE 0.16, RMSE 0.24 kcal/mol,
  Spearman 0.98.
- **1,5 pairs (backbone-like), d < 3.6 Å** (n = 174): V_xc MAE 0.20, Spearman 0.94.
  V_cl MAE 0.57 and E_inter MAE 0.59 kcal/mol.
- The conditioned and unconditioned charge models give the same errors.
- **Caveat: V_cl.** Absolute V_cl error is 0.6–1.5 kcal/mol, comparable to the
  conformational differences under discussion. Before using ΔV_cl, check its error
  on conformer differences (e.g. the NMA scans in the test split).

- **V_cl on conformer differences: usable.** 40 pair series (5smallPeptides
  conformers, S66x8 scans; each pair relative to its series mean):
  - ΔV_cl: MAE 0.24–0.32 kcal/mol against a spread of SD 12–17; Spearman 0.999,
    slope 1.00.
  - ΔV_xc: MAE 0.03–0.05 against SD 0.3–0.46; Spearman 0.73–0.89.
  - The absolute V_cl error largely cancels, so compare ΔV_cl within a series, not
    absolute values across molecules.

### NBO calibration on Bartlett 2013 fragments (no DFT needed)
- 70 Asn n→π* fragments (B3LYP/6-311++G(2d,p) NBO, identical geometries).
  Results: `npistar/results/bartlett/`.
- −V_xc(O···C′) vs NBO E(n→π*): Spearman 0.90. −V_cl: 0.59.
- Controlling for d, d² and θ, the partial Spearman is +0.47 for V_xc and −0.47 for
  V_cl. V_xc carries the environment dependence NBO calls n→π*; V_cl varies the
  opposite way.
- Linear map: E(n→π*) ≈ 0.74·(−V_xc) − 0.95 kcal/mol; |V_xc| is about 2.8 × E(2).

### Phase 1: Newberry 2013 amide/thioamide series (first test against experiment)
- **Data:**
  - Ac/thioAc-Pro-C(O/S)NMe2, compounds 3–6: B3LYP-optimized trans/cis × endo/exo
    geometries (SI Tables S25–S40), K_trans/cis in D2O and NBO E(n→π*) (SI Table S1).
    Curated in `npistar/curated/newberry2013_thioamides/`.
  - Results: `npistar/results/thioamides/`.
- **Contact:** acyl X → C′ of the C-terminal group. In trans it is the Bürgi–Dunitz
  contact (θ 106–121°, d 3.0–3.4 Å); in cis it is broken (d 4.3–4.8 Å).
- **Method:** Δ = trans − cis, Boltzmann-weighted over pucker with the SI B3LYP
  energies. ΔG_exp = −RT ln K.

| Cmpd | donor → acceptor | K | ΔV_xc | ΔV_cl (pair) | ΔV_xc (C=X groups) | ΔV_cl (groups) | NBO exo |
|---|---|---|---|---|---|---|---|
| 6 | thioamide → thioamide | 6.3 | −2.83 | −0.2 | −3.71 | −5.1 | 1.19 |
| 4 | thioamide → amide | 4.1 | −2.15 | −9.3 | −3.30 | −6.7 | 0.89 |
| 3 | amide → amide | 3.4 | −1.55 | −46.8 | −1.37 | −5.5 | 0.53 |
| 5 | amide → thioamide | 2.2 | −1.90 | −23.5 | −1.41 | −8.8 | 0.48 |

- **Result:**
  - Rank correlation with ΔG_exp: ΔV_xc +0.8 (right direction) and ΔV_cl −0.8 (wrong
    direction), at both the atom-pair and the group level.
  - QTAIM S in thioamides is nearly neutral (q ≈ +0.1 vs −1.23 for amide O), so a
    thioamide donor gives up most of the contact's electrostatic attraction, yet
    favours trans more. ΔV_xc grows instead.
  - V_xc misorders only 3 vs 5; NBO also puts these two close (0.53 vs 0.48).
- **Caveats:**
  - n = 4.
  - Gas-phase B3LYP geometries vs K measured in water.
  - Sulfur has the largest MIQA errors; DFT-IQA on these 16 structures is the first
    batch for the AIMAll machine.
  - Ester acceptors (1, 2: K 4.6, 7.8) still need structures (UMA).
- **UMA-s-1p1 for optimizations:** cached in `~/.cache/fairchem` (fairchem ignores
  `HF_HOME`); jobs set `HF_HUB_OFFLINE=1`.

### Phase 2: model compounds vs experiment (UMA geometries, gas phase)
- **Pipeline:** `npistar_build_conformers.py` (RDKit: stereo by CIP label; amide set
  trans and cis) → `npistar_optimize_conformers.py` (UMA-s-1p1 omol; minima labelled
  by amide isomer and ring pucker) → `npistar_minima_contacts.py` (MIQA on the
  recorded acyl X → C′ pair and the two C=X groups; point-charge tail beyond 6 Å).
- **Molecules:** 52, listed in `curated/phase2_molecules.csv`. All converged with no
  bonding changes, giving 425 minima.
- **Averaging:** Boltzmann over each isomer's minima (UMA energies, 298 K); Δ =
  trans − cis. Results: `npistar/phase2/miqa/`.

Spearman of ΔG_exp = −RT ln K against:

| Series | n | ΔV_xc pair | ΔV_cl pair | ΔV_xc groups | ΔV_cl groups | ΔG_UMA |
|---|---|---|---|---|---|---|
| Ac-Xaa-OMe, water (Kubyshkin/Kotch) | 11 | +0.78 | +0.82 | **+0.86** | +0.45 | +0.28 |
| Newberry 1–6 (Ac/thioAc × ester/amide/thioamide) | 6 | +0.14 | −0.54 | **+0.94** | −0.43 | −0.26 |
| acid → carboxylate, ΔΔ per residue | 18 | **+0.61** | +0.40 | +0.57 | −0.17 | +0.43 |

- **Reading:** the group-level (C=X···C=X) exchange–correlation tracks experiment in
  all three series; the group-level electrostatics do not. At the single atom-pair
  level, V_cl and V_xc are collinear in the ester series, because both follow the
  contact distance. This matches Popelier's (2024) atom vs fragment observation.
- **Acid → carboxylate:** experiment loses trans preference for every residue
  (ΔΔG +0.35 to +1.07 kcal/mol). ΔΔV_xc is positive (weaker) for every proline, and
  mean ΔΔV_xc between the groups is +2.4 kcal/mol.
- **Caveats:**
  - Gas phase. ΔG_UMA overestimates the carboxylate effect about tenfold (≈ 6–7 vs
    0.7 kcal/mol), and gas-phase carboxylates lose the trans Cγ-exo minimum.
  - In the gas phase, (4S)-hyp has a transannular H-bond (its known anomaly) and is
    the main outlier in the ester series.
  - Each series is small, so these are rank correlations with wide confidence
    intervals. The secondary-amide residues (Gly, Ala, Phe, Val, Ile; K 56–244) are
    sterically dominated and enter only through the paired ΔΔ comparison.

#### Phase 2b: Pandey 2013 4-substituted prolines as Ac-Xaa-OMe models
- **Setup:** 62 models (`curated/phase2b_pandey_models.csv`): Pro plus 30 4R, 28 4S,
  4-oxo, 3,4-dehydro and 4,4-F2. Same pipeline as Phase 2. 1647 minima, no bonding
  changes. Results: `npistar/phase2b/miqa/pandey_trans_minus_cis.csv`; analysis
  scripts in `npistar/analysis/`.
- **What K measures:** K comes from Ac-TYXN-NH2 in water, so the Tyr–Pro aromatic
  interaction contributes to it. The Ac-Xaa-OMe models capture only the
  substituent → pucker → n→π* part. ΔG_exp spans 1.25 kcal/mol (K 1.0–8.2).

Spearman of ΔG_exp against the Δ (trans − cis) of each predictor:

| Subset | n | ΔV_xc pair | ΔV_cl pair | ΔV_xc groups | ΔV_cl groups | exo fraction (trans) | ΔG_UMA |
|---|---|---|---|---|---|---|---|
| all | 62 | +0.67 | +0.64 | **+0.59** | +0.19 | −0.66 | +0.49 |
| 4R only | 30 | +0.37 | +0.37 | **+0.48** | +0.01 | −0.65 | −0.14 |
| 4S only | 28 | +0.38 | +0.39 | +0.25 | +0.03 | −0.39 | +0.27 |

Rank partial correlation with ΔG_exp, controlling for contact distance and exo fraction:

| Subset | ΔV_xc groups | ΔV_cl groups |
|---|---|---|
| all | +0.23 | +0.16 |
| 4R only | **+0.65** | +0.27 |
| 4S only | −0.41 | −0.14 |

- **Reading:**
  - Across the set, the group V_xc again tracks experiment and the group V_cl does
    not. The pair V_xc and V_cl are collinear (ρ = 0.96 between them), so the
    single-pair level cannot separate the two mechanisms, as in Phase 2.
  - Ring pucker is the main driver. The gauche effect sets exo vs endo, and that sets
    the contact distance; the exo fraction and group V_xc correlate at ρ = −0.63.
  - Within 4R (all exo-biased), group V_xc adds information beyond distance and
    pucker (partial +0.65); group V_cl adds little (+0.27).
- **Limits:**
  - Within 4S, ΔG_exp spans only 0.6 kcal/mol, and the gas-phase pucker populations
    are noisy. Nothing tracks experiment there, and group V_xc is anti-correlated
    after controlling for distance and pucker. Report this subset as inconclusive.
  - ΔG_UMA does not rank the 4R series (−0.14), so the MIQA trend is not just
    inherited from the UMA energies.
- **Next:** the explicit-water check below; Gaussian SMD and DFT-IQA batches are
  tracked under "Deferred DFT and DFT-IQA experiments".

#### Phase 2c: explicit water (UMA MD droplets) — done (2026-11-23)
- **Protocol (`scripts/npistar_solvated_md.py`):**
  - For each (isomer, pucker) state, start from the lowest gas-phase minimum: 402
    states over 114 molecules.
  - Water droplet carved from OpenMM's equilibrated TIP3P box: every water with O
    within 6 Å of the solute, no clashes (≈ 75 waters, ≈ 250 atoms).
  - Relax the waters (100 LBFGS steps, solute fixed), then Langevin MD at 298 K
    (0.5 fs, friction 0.01/fs): 0.2 ps equilibration, 0.3 ps production, 6 snapshots.
    A flat-bottom wall keeps the droplet together.
  - UMA-s-1p1 omol with merged experts per droplet: energies identical to default,
    ≈ 15 % faster. `turbo` fails on CPU (torch.compile).
- **MIQA (`npistar_minima_contacts.py --solvated / --strip-solvent`):**
  - Unconditioned charge model, as for every large structure.
  - Three variants per state: gas minimum, droplet snapshots, and the same snapshots
    with the water stripped. Stripping separates geometric from electronic
    (polarization, H-bond) solvent effects.
  - Water–carbonyl V_xc gives the H-bond competition covariate.
  - States are combined with the gas-phase Boltzmann weights, because the short MD
    gives no state free energies.
- **Analysis:** `npistar/analysis/phase2_solvated.py` writes
  `phase2_solv/trans_minus_cis_solvated.csv`.
- **Run:** all 402 states × 6 snapshots = 2412 droplets (54–116 waters, median 81).
  - No amide isomer flipped.
  - The pucker left its start state in 3 % of snapshots.
- **1. Water barely polarizes the contact.** Same snapshots with minus without water,
  aligned per snapshot:

  | Term | Water − no water (mean ± sd) | Typical value |
  |---|---|---|
  | pair V_xc | +0.08 ± 0.14 | −0.20 |
  | group V_xc | +0.03 ± 0.28 | −1.88 |
  | pair V_cl | −8.0 ± 4.7 | −168 |
  | group V_cl | −3.9 ± 1.9 | +19 |
  | q(acyl O) | −0.04 e | −1.21 e |

  - Water makes the electrostatic term about 5 % more attractive (the acyl O becomes
    more negative).
  - It leaves V_xc unchanged within 0.1 kcal/mol.
  - Hence solvated and stripped give the same correlations below. Every difference to
    the gas phase comes from geometry: thermal snapshots instead of the minimum.
- **2. The contact survives in water.** Mean trans − cis over 114 molecules:

  | Term | Gas minimum | Water |
  |---|---|---|
  | d (Å) | −1.24 | −1.22 |
  | pair V_xc | −2.12 | −1.81 |
  | group V_xc | −3.89 | −3.65 |
  | pair V_cl | −55.8 | −56.1 |
  | group V_cl | −9.0 | −10.9 |

  - Across molecules, gas and water trans − cis rank-correlate: ρ = 0.74 (V_xc),
    0.70 (V_cl), 0.69 (group V_xc).
- **3. Correlation with experiment.** Spearman of ΔG_exp vs trans − cis:

  | Set | Variant | n | pair V_xc | pair V_cl | group V_xc | group V_cl |
  |---|---|---|---|---|---|---|
  | Ac-Xaa-OMe, water (Kubyshkin/Kotch) | gas | 11 | 0.57 | 0.65 | 0.76 | 0.20 |
  | | water | 11 | 0.57 | 0.41 | 0.56 | 0.05 |
  | Pandey all | gas | 62 | 0.64 | 0.57 | 0.54 | 0.33 |
  | | water | 62 | 0.38 | 0.13 | 0.08 | 0.20 |
  | Pandey 4R | gas | 30 | 0.25 | 0.21 | 0.38 | 0.23 |
  | | water | 30 | 0.14 | 0.14 | 0.22 | 0.00 |
  | Pandey 4S | gas | 28 | 0.45 | 0.42 | 0.26 | 0.25 |
  | | water | 28 | 0.13 | 0.05 | −0.05 | 0.30 |
  | acid → carboxylate ΔΔ | gas | 18 | 0.57 | 0.38 | 0.57 | −0.14 |
  | | water | 18 | 0.36 | 0.49 | 0.37 | 0.03 |

  - "gas" here is the lowest minimum per state with the unconditioned charge model,
    so it differs slightly from Phase 2/2b (all minima, conditioned model).
  - Stripped is within 0.05 of water everywhere except Newberry 1–6 (not shown).
    With n = 6 a single swap moves ρ by about 0.3: gas group V_xc is 0.94, water 0.49.
  - Pair V_xc stays the best or joint-best single term in water. V_cl loses more than
    V_xc (Pandey 0.57 → 0.13, OMe 0.65 → 0.41).
  - All correlations drop with snapshots. Since water itself changes nothing (1.), the
    drop is thermal geometric noise. The snapshots come from one 0.3 ps trajectory per
    state and are strongly correlated (within-state sd of pair V_xc 0.05 kcal/mol), so
    they don't sample the slow ring and side-chain motions that set the Pandey ranking.
- **4. H-bond competition.** Summed water–atom V_xc (6-snapshot mean, kcal/mol):

  | Atom | trans | cis | trans − cis (± sd) |
  |---|---|---|---|
  | acyl O | −33.6 | −37.1 | +3.4 ± 9.0 |
  | C-terminal X | −25.9 | −24.7 | −1.2 ± 9.0 |

  - In trans, the acyl O donating into C′ takes about 3.4 kcal/mol less V_xc from
    water (SEM ≈ 0.85).
  - That is the same size as the pair n→π* V_xc (−1.8 to −3.9). Water partly
    compensates the trans preference, a candidate reason why K in water is smaller
    than gas-phase estimates.
  - Only DFT-IQA on the snapshots (D5) can confirm the water–solute V_xc magnitudes:
    the model never saw water clusters this large.
- **Caveats:**
  - Short MD (0.5 ps total).
  - One trajectory per state.
  - Gas-phase state weights.
  - About 80-water droplet with a wall, no periodic bulk.
  - A longer-MD rerun would only tighten point 3. Points 1, 2 and 4 are per-snapshot
    effects and already clear.

### Phase 3: proteins (first pass, 2026-11-23)
- **Set (`scripts/npistar_select_proteins.py`):**
  - From the 1977 sub-Å entries, exclude non-standard monomers (314), fewer than 30
    residues or more than 6000 deposited atoms (54), R_free > 0.20 (76), and 5 entries
    without a cluster.
  - Take entries best resolution first, one per RCSB 30 %-identity cluster: 357
    proteins, 75 058 residues; 102 refined with SHELXL.
- **Preparation (`scripts/npistar_prepare_proteins.py`):**
  - First model, altloc A, protein chains.
  - Chains split at backbone breaks; segments shorter than 3 residues dropped.
  - Non-standard residues mapped to their parents. Missing side-chain atoms added;
    missing residues not built.
  - Backbone waters (O within 3.5 Å of N/O) kept by occupancy, each ≥ 2.4 Å from all
    protein heavy atoms and from the waters kept before it.
  - H added at pH 7 (PDBFixer). H and added heavy atoms minimized with Amber14/TIP3P,
    deposited heavy atoms fixed. Raises if two atoms are closer than 0.75 Å.
  - 354 of 357 prepared. 3EA6 (template error), 1V0L and 1MN8 (deposited clashes)
    are excluded.
  - Models have 577–11 447 atoms (median 3147). UMA H-relaxation was dropped: one
    force call takes ≈ 47 s for 3180 atoms on CPU.
- **MIQA (`scripts/npistar_protein_contacts.py`):**
  - Whole protein plus waters, unconditioned charge model, ≈ 1 min and 60–200 GB per
    protein on CPU.
  - Per residue i: d, θ, φ/ψ/ω, C′(i) pyramidalization, pair and group terms of
    O(i−1)···C′(i), and the H-bond V_xc on O(i−1) and O(i).
  - Per-residue DSSP and B-factors come from `scripts/npistar_protein_annotations.py`.
  - Analysis: `npistar/analysis/phase3_proteins.py`.
- **Bugs found and fixed on the way:**
  - Overlapping crystallographic waters (alternative sites) and a PDBFixer OXT placed
    on top of O. Now caught by the clash check.
  - `torch.cdist`'s matrix-product mode is not symmetric to float precision, so a
    pair at the 6 Å cutoff could become a single directed edge. `radius_graph` now
    uses exact distances; small-molecule results are unaffected.

**Results (353 proteins, 73 161 residues; window d ≤ 3.22 Å, 99° ≤ θ ≤ 119°)**

| DSSP | n | median d | in window | V_xc pair | V_xc groups | V_cl groups |
|---|---|---|---|---|---|---|
| α | 17 898 | 2.95 | 74 % | −3.11 | −6.95 | +28.9 |
| π | 349 | 3.11 | 33 % | −2.60 | −6.93 | +29.3 |
| 3₁₀ | 3121 | 3.02 | 39 % | −2.33 | −4.66 | +26.4 |
| PPII | 1530 | 3.08 | 27 % | −1.95 | −5.17 | +10.4 |
| turn | 8869 | 3.18 | 28 % | −1.57 | −3.73 | +25.7 |
| β | 19 897 | 3.88 | 6 % | −1.38 | −5.30 | +21.0 |
| coil | 12 429 | 3.41 | 15 % | −1.16 | −4.07 | +16.8 |
| cis peptides (no contact) | 270 | 4.37 | — | −0.34 | −2.06 | +22.5 |

- **Contacts:** 30 in-window contacts per 100 residues (median over proteins), i.e.
  about a third of residues, as reported (Newberry 2014).
- **Energy scale:** in-window V_xc has median −3.1 kcal/mol (IQR −3.9 to −2.5), inside
  the Bartlett calibration range (−4.2 to −1.1).
  - Calibrated E(2): ≈ 39 kcal/mol per 100 residues (median protein).
  - Excess V_xc over the through-bond baseline (cis, −0.34): −82 kcal/mol per 100
    residues.
- **Atom vs group level, contact vs no contact:**

  | Quantity | in window | cis (no contact) |
  |---|---|---|
  | Pair V_cl, O···C′ | −188 | −135 |
  | Pair V_xc, O···C′ | −3.1 | −0.3 |
  | Group V_cl | +27.0 (repulsive in 100 % of 21 807 contacts) | +22.5 |
  | Group V_xc | −6.6 | −2.1 |

  - At the atom level, electrostatics dominate and favour the contact.
  - At the group level, the C=O···C=O electrostatics are repulsive and, in helices
    (+28.9), more repulsive than without a contact. Delocalization is the attractive
    group term that grows with contact formation (−2.1 → −7.0 in α).
  - In β/coil contacts, the group V_cl (+14) is less repulsive than in cis, so the
    electrostatic picture depends on secondary structure.
  - Consistent with Phase 2 and with Popelier's atom vs fragment flip, now at proteome
    scale.
  - **Qualified by the group-definition check below:** the "100 % repulsive" result
    holds for C=O groups and O=C–N–H units, but both carry a QTAIM net charge. For
    near-neutral peptide-plane units, V_cl is small (+1.8, repulsive in 69 %).
- **Pyramidalization test: inconclusive.**
  - C′(i) displacement towards O(i−1) has median 3–10 mÅ.
  - Its correlation with V_xc is ρ = +0.12, falling to partial +0.06 (d, θ) and +0.04
    (all covariates). The partial for V_cl is ≈ 0.
  - SHELXL and other refinements give the same numbers.
  - The observable is too small against coordinate error and refinement restraints to
    discriminate. Report it as a negative result.
- **¹³C′ shift test (BMRB; `npistar/analysis/phase3_bmrb_shifts.py`): no
  discriminating signal.**
  - Data: 8618 C′ shifts from 58 BMRB entries (first gap-free BLAST hit per entity,
    residue identity checked), 7995 matched to trans contacts in 57 proteins. Shifts
    are centred per BMRB entry to remove referencing offsets.
  - Base OLS (residue type of i and i+1, DSSP class, φ/ψ harmonics) gives R² = 0.40.
  - Gain in R² from adding each term:

    | Term added | all residues | α-helix |
    |---|---|---|
    | V_xc (pair) | +0.001 | +0.003 |
    | V_cl (pair) | +0.000 | +0.001 |
    | group V_xc + group V_cl | +0.005 | +0.010 |
    | d + θ | +0.002 | +0.004 |

  - The C′ shift is set by residue type and backbone conformation. Neither
    delocalization nor electrostatics of the contact adds meaningful information, so
    the data do not support Worley's "dipole–dipole explains the shielding" either.
    Like pyramidalization, report it as a non-discriminating observable.
- **Next:** Phase 4 collagen and fluoroproline structures with the same pipeline.

### Phase 4: collagen and fluoroprolines — done (2026-11-23)
- **Crystal tier (14 entries).**
  - Collagen entries with whole triple helices in the ASU:

    | Group | Entries |
    |---|---|
    | PPG | 1K6F, 2CUO, 3AH9 |
    | POG | 3B0S |
    | OOG | 1WZB |
    | PPG host | 3A0A (guest OPG), 3A19 (guest OOG), 1X1K (guest P-alloHyp-G) |
    | POG host | 3B2C (guest 4S-hyp at Xaa), 2G66 (guest 3S-Hyp at Xaa), 4Z1R (Gly→Ala) |

  - Thioredoxin Pro76 / 4R-FPro76 / 4S-FPro76: 4HU7 / 4HUA / 4HU9.
  - Left out:
    - 4OY5, 1V4F/1V6Q/1V7H, 1A3I, 1G9W: the ASU holds only part of a helix.
    - 6SYJ: unknown residue 2L6.
    - 2Q6P: CRO chromophore, and no Pro reference structure.
- **Substituted prolines in the preparation** (`npistar_prepare_proteins.py`,
  `npistar_restore_substituents.py`):
  - Hyp, hyp (HZP), 3-Hyp (HY3), Flp (FP9) and flp (4FB) are protonated as Pro. The
    deposited substituent then replaces the ring H it points to, placed along that C–H
    bond at ideal length (median deviation 3°).
  - The CIP configuration is checked against the residue type: 287 substituents, all
    consistent after one correction.
  - 1X1K's guest is alloHyp (4S), deposited as HYP; an explicit override renames it.
  - The conformer that carries the substituent is kept: 4HUA's F exists only in
    altloc B (occupancy 0.75).
  - 3B2C's hyp rings are strained as deposited (C–C–O 91°).
- **In-silico tier** (`npistar_collagen_variants.py`):
  - 15 (Xaa-Yaa-Gly)₉ variants from Shoulders & Raines 2009, Table 2:
    - with a T_m (°C): PFlpG 91, POG 65, OOG 65, flpPG 58, PClpG 52, PPG 36, clpPG 33,
      flpFlpG 30;
    - "no helix": clpClpG, OPG, PhypG, FlpPG, ClpPG, hypPG, and PflpG (n = 7).
  - All are built on the same template (3B0S chains A–C).
  - Every ring's Cγ is set to an ideal envelope and its substituents are rebuilt with
    the right configuration. Termini are neutral (NH₂/COOH), with no water.
  - Each variant is relaxed with UMA in all 4 (Xaa, Yaa) pucker combinations, and the
    lowest-energy combination is analysed.
  - Bulky 4S substituents at an endo Xaa start in clashes with the neighbouring strand
    (O···Hα 1.1 Å). Relaxation removes them, and the bonds must equal the intended
    topology.
- **MIQA:** unconditioned charge model; rows by role:

  | Row | Contact |
  |---|---|
  | X | O(Gly)···C′(Xaa) |
  | Y | O(Xaa)···C′(Yaa) |
  | G | O(Yaa)···C′(Gly) |

  The interstrand Gly N–H···O=C(Xaa) H-bond comes in as the V_xc of O(Xaa) with H
  atoms of other residues. Analysis: `npistar/analysis/phase4_collagen.py`.

- **Crystal results** (medians; rows within 3 residues of a chain end excluded):
  - **The Yaa contact dominates.** In every collagen crystal, row Y (O(Xaa)···C′(Yaa))
    is the n→π* contact:

    | Row | d (Å) | V_xc (kcal/mol) | group V_xc |
    |---|---|---|---|
    | Y | 2.86–2.90 | −2.8 to −3.6 | −7.6 to −9.0 |
    | X | 3.02–3.17 | −1.2 to −2.1 | — |
    | G | 3.08–3.17 | −1.1 to −1.3 | — |

    - Through the Bartlett map: about 1.4 kcal/mol E(2) per Yaa contact, about 0 for
      X and G.
    - The Yaa contact equals the α-helix median (−3.11).
    - θ is 87–92°, below the 99–119° window of globular proteins: collagen's contact
      approaches C′ more perpendicularly.
  - **The helix sets the puckers by position.**
    - Xaa endo (Pro 62–100 %); Yaa exo (Pro 0–22 % endo, Hyp 0 %).
    - Guests follow their position, not their substituent:
      - 4R-Hyp at Xaa stays endo (3A0A);
      - alloHyp (4S) at Yaa stays exo (1X1K);
      - Hyp at Xaa is exo only in the all-Hyp OOG contexts (1WZB, 3A19).
  - **Pro → Hyp at Yaa (T_m: PPG 36 °C, POG 65 °C, OOG 65 °C).**
    - Y V_xc:

      | Peptide | Entries | Y V_xc |
      |---|---|---|
      | PPG | 1K6F, 2CUO, 3AH9 | −2.96, −3.11, −3.18 |
      | POG | 3B0S | −3.25 |
      | OOG | 1WZB | −3.56 |

    - Group V_xc: −7.6 to −8.0 (PPG), −8.25 (POG), −8.95 (OOG).
    - Inside one crystal (3A19, OOG guest in PPG), Hyp at Yaa vs Pro at Yaa:
      V_xc −0.32, group V_xc −0.58.
    - **Electrostatics by group definition** (Yaa row; see "Pre-submission checks"):

      | Definition | PPG (3 crystals) | POG | OOG | 3A19 Hyp − Pro |
      |---|---|---|---|---|
      | C=O V_cl | +4.2 to +4.6 | +4.8 | +5.2 | +0.69 |
      | C=O V_cl − monopole | −5.8 to −6.0 | −5.8 | −6.2 | +0.19 |
      | O=C–N–H V_cl | +23.9 to +24.9 | +23.2 | +22.5 | −1.22 |
      | Plane V_cl | −3.8 to −4.1 | −4.0 | −4.9 | −0.01 |
      | V_xc (C=O / O=C–N–H / plane) | — | — | — | −0.58 / −1.94 / −2.04 |

    - The earlier statement "Hyp makes the group electrostatics more repulsive" holds
      only for C=O groups, and comes from their net-charge monopole. Without the
      monopole the change is +0.19.
      - For O=C–N–H units, Hyp makes V_cl less repulsive (−1.2).
      - For near-neutral planes, nothing changes in 3A19, and OOG is slightly more
        attractive.
      - Withdrawn.
    - **Robust:** Hyp at Yaa strengthens the delocalization of the Yaa contact under
      every definition (within 3A19: −0.6, −1.9, −2.0 kcal/mol; OOG strongest
      throughout). The sign of the electrostatic change depends on the definition.
      Note that n = 6 Hyp residues in 3A19.
    - At the near-neutral plane level, the collagen Yaa contact is electrostatically
      attractive (V_cl ≈ −4), unlike the globular in-window median (+1.8).
    - **Caveat:** the spread between crystals is of the same order. Thioredoxin
      4HUA/4HU9 vs 4HU7 differ by a median 0.2 kcal/mol per residue (max 2.9) far from
      the mutation, so between-crystal differences below about 0.3 are noise. Only
      OOG and the within-crystal 3A19 comparison clearly exceed it.
  - **Destabilizing guests change the contacts little (≤ 0.3 kcal/mol V_xc).**

    | Guest | Change |
    |---|---|
    | OPG (3A0A) | the next contact weakens: V_xc +0.19, V_cl +4.4 |
    | alloHyp at Yaa (1X1K) | V_xc −0.01 |
    | 4S-hyp at Xaa (3B2C) | V_xc −0.11 |
    | 3S-Hyp at Xaa (2G66) | V_xc −0.12 |

    Where the helix forms anyway, its geometry forces the puckers. The
    substituents' (de)stabilization must therefore come from the cost of forcing
    the pucker (ring strain, preorganization of the unfolded strand), not from the
    folded-state contact. Folded-state MIQA cannot see that; the in-silico pucker
    scan below addresses it.
  - **Thioredoxin Pro76 is cis (ω ≈ 0°):** row 76 has no contact (d 4.2–4.3 Å, V_xc
    −0.2 for Pro, 4R-FPro and 4S-FPro alike). Both FPro stay endo. The neighbouring
    rows (77, 78) differ by ≤ 0.4 kcal/mol, inside the noise between crystals. This
    is the no-contact control: fluorination at a cis proline leaves the backbone
    n→π* contacts unchanged.

- **Variant results** (60 relaxations, all converged with fmax ≤ 0.05 eV/Å, all
  bonds kept, no pucker flipped during relaxation; `phase4/variants_summary.csv`):
  - **Pucker choice in the helix.**
    - 11 of 15 variants are lowest with Xaa endo / Yaa exo, the collagen pucker pair.
    - PhypG puts its Yaa endo; forcing exo there costs 2.8 kcal/mol per ring
      (consistent with "no helix").
    - clpPG and clpClpG choose Xaa exo, against the literature (clp is endo).
  - **Folded-state contacts do not predict helix formation or T_m.**
    - The "no helix" variants FlpPG, ClpPG and OPG have Yaa contacts as strong as
      PFlpG (V_xc −3.25 to −3.28 vs −3.16).
    - Across all 15, ρ(T_m, −V_xc_Y) = −0.42.
    - Among the 8 helix formers, Yaa pair V_xc, group V_xc, V_cl and group V_cl all
      give ρ 0.55–0.61, so no term is preferred.
    - In silico, PPG has a slightly stronger Yaa contact than POG (−3.30 vs −3.07),
      opposite to the crystals (−3.1 vs −3.25). The 0.2–0.3 kcal/mol Hyp effect is
      not robust to the model (gas phase, no water around the OH).
  - **Preorganization explains helix formation.** Free-residue pucker preference
    (trans Ac-Xaa-OMe, UMA minima, Boltzmann at 298 K):

    | Residue | p(endo) | E_endo − E_exo (UMA) | Literature |
    |---|---|---|---|
    | Pro | 0.71 | −0.60 | −0.41 |
    | Hyp | 0.43 | +0.21 | exo |
    | hyp | 0.94 | −2.24 | endo (gas-phase transannular H-bond exaggerates it) |
    | Flp | 0.19 | +0.88 | +0.85 |
    | flp | 0.86 | −0.94 | −0.61 |
    | Clp | 0.63 | +0.01 | exo |
    | clp | 0.35 | +0.40 | **endo: UMA wrong** |

    - Penalty per triplet: −RT ln[p_endo(Xaa) · p_exo(Yaa)].
      - No-helix variants have higher penalties: median 1.24 vs 0.81 kcal/mol;
        Mann–Whitney p = 0.010 (n = 15), p = 0.015 without Cl (n = 11).
      - ρ(T_m, −penalty) = +0.63 (n = 15), +0.65 without Cl.
      - Within the helix formers ρ is only +0.03 to +0.20.
    - Outliers:
      - hypPG: penalty underestimated through the gas-phase hyp H-bond.
      - flpFlpG: lowest penalty, yet T_m only 30 °C. Its Yaa contact is the weakest of
        all variants (V_xc −2.73, group −6.72 vs ≤ −3.0 / −7.5 elsewhere). This fits the
        interstrand clash proposed for flpFlpG: the folded-state contact catches what
        preorganization misses.
  - **Phase 4 reading:**
    - The collagen n→π* contact is real and delocalized: Yaa row, V_xc ≈ −3.2,
      ≈ 1.4 kcal/mol E(2) per contact.
    - Hyp at Yaa strengthens it slightly in crystals through V_xc, under every group
      definition. The electrostatic change depends on the definition. In silico the
      V_xc effect does not hold.
    - The ring substituents' effect on stability runs mainly through pucker
      preorganization of the free residue (gauche effect): it separates
      helix-formers from non-formers. The folded-state contact energy does not, but
      it does flag the sterically clashing flpFlpG.
    - The substituent does not tune collagen through the folded-state n→π* energy.
      It decides whether the strand arrives with the pucker that the n→π*-bearing
      helix needs.
  - **Caveats:**
    - Gas-phase relaxations of one template.
    - The literature T_m comes from different labs and concentrations.
    - n = 8 helix formers.
    - UMA gets the chloroproline pucker preferences wrong, so the Cl variants are
      unreliable (D9 now includes Cl).
    - Entropic preorganization is approximated by monomer pucker populations.

### Pre-submission checks: group definition and difference tests (2026-11-23)
- **Why:**
  - QTAIM C=O groups carry a net charge, so "group V_cl repulsive" might be a monopole
    artefact.
  - "Group V_xc beats group V_cl" compares two dependent correlations; it needs a
    test of their difference.
- **Group definitions.** Donor and acceptor units of the contact O(i−1)···C′(i);
  they share no atoms and are not bonded to each other:

  | Definition | Donor | Acceptor | Net charge per unit |
  |---|---|---|---|
  | C=O | C=O(i−1) | C=O(i) | **+0.29 e** |
  | O=C–N–H | O=C(i−1)–N(i)–H(i) | O=C(i)–N(i+1)–H(i+1) | **−0.53 e** |
  | Peptide plane | Cα(i−1)Hα–C=O–N–H(i) | C=O(i)–N–H(i+1)–Cα(i+1)Hα | **−0.08 e** |

  - The compensating charge sits on Cα/Hα. Every non-bonded partition leaves out
    Cα(i), so a fully neutral pair of units does not exist. The peptide planes come
    closest.
  - For Pro, CδH₂ replaces N–H.
  - For each definition we also report V_cl minus the monopole energy of the net
    charges, Q_D·Q_A/R between the unit centroids.
  - Code:
    - `npistar_protein_contacts.py` and `npistar_minima_contacts.py`: `group_*`,
      `amide_*` and `plane_*` columns with charges and monopole, through
      `iqa_pipeline.fragment_interaction`.
    - Small molecules: the same units from the bond graph, with the acyl CH₃ and the
      ester/amide methyls as the Cα analogues. The donor plane there is −0.45 e,
      because Cα(i), bonded to C′, holds the compensating charge.
- **Proteins (353 proteins, 21 807 in-window contacts; medians, kcal/mol):**

  | Definition | V_cl | Repulsive | Monopole | V_cl − monopole | V_xc | Window − cis: V_cl | Window − cis: V_xc |
  |---|---|---|---|---|---|---|---|
  | C=O | +27.0 | 100 % | +8.7 | +18.2 (94 % repulsive) | −6.6 | +4.5 | −4.5 |
  | O=C–N–H | +16.5 | 100 % | +32.5 | −16.1 (1 %) | −22.9 | −0.8 | −6.0 |
  | Peptide plane | +1.8 | 69 % | +0.5 | +1.3 (63 %) | −25.3 | −3.9 | −2.7 |

  - The requested O=C–N–H units are repulsive in every contact, but their monopole
    (+32.5) exceeds the total. Without it, the remainder is attractive. That
    repulsion comes from like net charges, not from the contact.
  - For near-neutral planes, the contact electrostatics are small and mostly
    repulsive (+1.8). Forming the contact (window vs cis) makes both terms more
    attractive by similar amounts: V_cl −3.9, V_xc −2.7.
  - α vs β gives the same picture: plane V_cl +2.7 vs +4.5, V_xc −25.7 vs −23.9.
  - **Robust statement:** the contact gains exchange–correlation stabilization under
    every definition (−2.7 to −6.0 vs cis). Whether its electrostatics are repulsive
    depends on the definition and is driven by the QTAIM net charges. Drop "repulsive
    in all contacts" as evidence against electrostatics, or report it only together
    with this table.
- **Difference tests (Phase 2/2b; `npistar/analysis/dependent_correlations.py`).**
  - Method: paired bootstrap of Δρ = ρ(ΔG_exp, ΔV_xc) − ρ(ΔG_exp, ΔV_cl), 10 000
    resamples, plus Steiger's Z.
  - Pooled: the n-weighted Δρ over OMe, Newberry, acid→carboxylate and Pandey (n = 97).
  - Per-series results:

    | Comparison | OMe (11) | Newberry (6) | acid→carb. (18) | Pandey (62) | 4R (30) | 4S (28) | Pooled Δρ [95 % CI], p |
    |---|---|---|---|---|---|---|---|
    | pair V_xc − pair V_cl | −0.04 | +0.69 | +0.22 | +0.04 | 0.00 | −0.01 | +0.09 [−0.05, 0.21], 0.08 |
    | C=O group V_xc − V_cl | +0.42 (Steiger p 0.04) | **+1.37** | **+0.75** | **+0.40** | **+0.47** | +0.22 | **+0.51 [0.29, 0.73], < 0.001** |
    | C=O, V_cl − monopole | +0.21 | +1.26 | **+0.68** | **+0.36** | **+0.35** | +0.17 | **+0.45 [0.24, 0.66], < 0.001** |
    | O=C–N–H V_xc − V_cl | +0.86 | +0.06 | −0.31 | **+1.02** | +0.30 | **+0.75** | **+0.69 [0.43, 0.93], < 0.001** |
    | O=C–N–H, V_cl − monopole | +0.79 | 0.00 | +0.28 | **+0.98** | +0.55 | **+0.86** | **+0.75 [0.50, 0.99], < 0.001** |
    | plane V_xc − V_cl | −0.38 | **+1.66** | −0.20 | −0.21 (p 0.99, V_cl better) | −0.17 | +0.22 | −0.12 [−0.28, 0.03], 0.93 |
    | plane, V_cl − monopole | −0.25 | +1.66 | −0.10 | −0.15 | −0.07 | +0.34 | −0.04 [−0.21, 0.12], 0.67 |
    | group V_xc − *pair* V_cl | +0.05 | +1.49 | +0.18 | −0.05 | +0.11 | −0.14 | +0.09 [−0.04, 0.20], 0.07 |

    Bold: bootstrap p < 0.05.
  - Bartlett NBO: −V_xc vs −V_cl, ρ 0.90 vs 0.59, Δρ +0.31 [0.17, 0.48], Steiger
    Z 7.2, p < 0.001.
  - With explicit water (Pandey snapshots), pair V_xc beats pair V_cl:
    Δρ +0.25 [0.10, 0.42], p 0.001. The C=O group difference vanishes:
    −0.11, p 0.78.
- **Reading:**
  - "Group V_xc beats group V_cl" is significant pooled and in 4 of 6 series for C=O
    groups. It survives removing the monopole and holds for O=C–N–H units.
  - It does **not** hold for the larger peptide-plane units. There V_cl tracks
    experiment as well or better (Pandey: plane V_cl 0.66 vs V_xc 0.45), probably
    because the trans−cis change of the whole fragment geometry (methyl and ring
    positions) enters V_cl.
  - Neither term is separable from the other at the atom-pair level, and group V_xc
    does not beat pair V_cl.
  - The paper should claim:
    - the carbonyl-group (and amide-unit) exchange–correlation tracks experiment
      better than the electrostatics of the same groups, with the tests above;
    - the result depends on the fragment definition (atom pair, C=O, amide, plane);
    - NBO E(n→π*) is V_xc-like, not V_cl-like (Bartlett, Z 7).
  - Not "electrostatics fail" in general.

## Deferred DFT and DFT-IQA experiments (Gaussian 16 + AIMAll)

Not run yet; to be done later, Gaussian on Dresden (`module load Gaussian/16.C.01`), AIMAll
wherever it is available. One row per experiment; update the status here when a batch
is run. Inputs go to `npistar/dft/<batch>/`.

**Common protocol.** M06-2X/jun-cc-pVDZ (the training labels' level), closed shell,
`int=ultrafine`, `output=wfx` for AIMAll, and `pop=nbo` where NBO E(2) is listed. IQA
with the same AIMAll settings as the training labels. Compare MIQA to DFT-IQA on the
same geometry, with the same charges (total charge conditioned or not, as in the
MIQA run being validated).

| # | Batch | Structures | Gaussian | AIMAll / analysis | Purpose | Status |
|---|---|---|---|---|---|---|
| D1 | Newberry thioamides | 16 SI geometries (`curated/newberry2013_thioamides/`) | SP + wfx + NBO | IQA; ΔV_xc, ΔV_cl (pair, group) trans − cis | MIQA on S (largest errors) and the Phase 1 result; NBO at our level | to do |
| D2 | Phase 2 model compounds | lowest trans-exo, trans-endo, cis-exo, cis-endo minimum of ~15 compounds spanning K (ester, Newberry 1–6, acid/carboxylate pairs) ≈ 60 | SP + wfx + NBO | IQA; check the Phase 2 tables with DFT-IQA | ground truth for the main small-molecule result; V_xc ↔ E(2) calibration at our level | to do |
| D3 | Pandey models | lowest trans and cis minimum of ~20 Pandey models (4R and 4S, both pucker extremes) ≈ 40 | SP + wfx | IQA | ground truth for Phase 2b, in particular the inconclusive 4S subset | to do |
| D4 | Solvent effect on geometries | the D2/D3 minima | SMD(water) reoptimization + SP | — (then MIQA on the SMD geometries) | do gas-phase geometries bias the trans − cis Δ? | to do |
| D5 | Explicit-water snapshots | cut-outs from the solvated UMA MD (solute + waters within 3.5 Å of the C=X groups, ≈ 10–20 waters), ~30 snapshots | SP + wfx | IQA incl. water–carbonyl V_xc | MIQA in explicit water (H-bonded carbonyls are rare in training) | to do |
| D6 | Bartlett 2013 fragments | 70 fragments (`curated/bartlett2013_fragments/`) | SP + wfx + NBO | IQA | NBO calibration at our level (published NBO is B3LYP) | to do |
| D7 | Protein cut-outs | ~100 capped di/tripeptide cut-outs from Phase 3, spanning the V_xc range and all secondary-structure classes, with H-bonding partners of O(i) | SP + wfx | IQA | MIQA holds in the protein context | to do |
| D8 | Torsion and pucker scans | Ac-Pro-OMe: ω scan (0–180°, 15° steps) and exo ↔ endo path (~10 points), constrained opts | opt + wfx per point | IQA, REG | REG over trans ↔ cis and exo ↔ endo with DFT-IQA | to do |
| D9 | Collagen cut-outs (Phase 4) | ~20 capped Xaa-Yaa-Gly cut-outs with interstrand partners from the POG/PPG crystals and the relaxed Flp/flp/Clp/clp variants | SP + wfx | IQA | per-residue contact energies in collagen; MIQA on Cl (rare in training) and F next to the contact | to do |

Not Gaussian but also deferred: Mu_Intra(A) model for the point-multipole baseline
(training postponed while alpha is unreachable; the AIMAll labels exist).

## Order

| Week | Work |
|---|---|
| 1 | Phase 0.1–0.3 (pipeline, extractor, val-set go/no-go) |
| 2 | Phase 1 (Popelier + Cockroft + thioamides); manual literature downloads |
| 2–3 | Phase 2 structures + MIQA; prepare DFT-IQA batch 1 |
| 3–5 | Phase 3 preparation + inference + analyses |
| 5–6 | Phase 4; DFT-IQA batches run wherever AIMAll is available |

## Decisions

- **Paper models.** Run dirs are under `/data/horse/ws/maho053h-iqa-training/iqa/`; use
  `checkpoints/best_val_checkpoint/inference_ckpt.pt` in each.

  | Model | Run dir |
  |---|---|
  | Subterms: run 6, triangle head + fraction closure | `202611-0517-0648-cf0d` |
  | Charge, total-charge conditioned, triangle head (small molecules) | `202611-0415-2605-7719` |
  | Charge, unconditioned, triangle head (peptides with several residues, proteins) | `202611-0415-2614-dd9d` |
  | Dipole, triangle head | `202611-0414-5812-1217` |

- **Level of theory: M06-2X/jun-cc-pVDZ.** The training labels used it, so the DFT-IQA
  batches and the NBO E(2) calibration use it too. Popelier's balances (B3LYP-D3) are
  therefore compared by trend only.
- **Structure-prep env:** `/data/horse/ws/maho053h-iqa-training/conda_npistar`
  (conda-forge: gemmi 0.7.5, pdbfixer, openmm 8.6.1, dssp 4.6.1, rdkit, pandas, pypdf).
  `reduce` is not on conda-forge, so hydrogens come from PDBFixer
  (`addMissingHydrogens(7.0)`). `mkdssp` 4.x needs mmCIF input; write it with gemmi.
  Keep MIQA inference in `conda_maxi`.

## Open items
- Manual downloads: DeRider 2002 (10.1021/ja0166904), Kotch 2008, Kubyshkin 2016 NJC
  (10.1039/c5nj03611a), Mykhailiuk/Kubyshkin kinetics, Newberry 2014 SI (192-structure
  list), Bartlett 2013 SI dataset.
