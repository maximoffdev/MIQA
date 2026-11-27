# 07 DFT-IQA validation (planned, not run)

Direct DFT-IQA checks of the key systems. Gaussian 16 (`module load Gaussian/16.C.01` on
Dresden), AIMAll wherever available. Inputs and outputs go to `$NPISTAR_WORK/dft/<batch>/`;
scripts and the comparison with MIQA go here once a batch is run.

**Protocol.** M06-2X/jun-cc-pVDZ (the level of the MIQA training labels), closed shell,
`int=ultrafine`, `output=wfx` for AIMAll, `pop=nbo` where NBO E(2) is listed. IQA with
the AIMAll settings of the training labels. MIQA and DFT-IQA are compared on the same
geometry, with the same charge model as the MIQA run being checked.

| # | Batch | Structures | Gaussian | Analysis | Checks | Status |
|---|---|---|---|---|---|---|
| D1 | Newberry thioamides | trans/cis minima of compounds 1–6 (03_model_compounds) | SP + wfx + NBO | IQA; ΔV^X_ee, ΔV_cl (pair, group) | MIQA on S (largest errors); Supplementary Fig. S1 | to do |
| D2 | Model compounds | lowest trans-exo, trans-endo, cis-exo, cis-endo minimum of ~15 compounds spanning K (esters, (thio)amides, acids/carboxylates), ≈ 60 | SP + wfx + NBO | IQA | Fig. 8c, Table 2; V^X_ee ↔ E(2) calibration at our level | to do |
| D3 | Pandey models | lowest trans and cis minimum of ~20 models (4R and 4S, both puckers), ≈ 40 | SP + wfx | IQA | Fig. 8c, in particular the 4S subset | to do |
| D4 | Solvent effect on geometries | the D2/D3 minima | SMD(water) reoptimization + SP | MIQA on the SMD geometries | do gas-phase geometries bias trans − cis? | to do |
| D5 | Explicit-water snapshots | cut-outs of the UMA MD droplets (solute + waters within 3.5 Å of the C=X groups), ~30 | SP + wfx | IQA incl. water–carbonyl V^X_ee | 04_explicit_water | to do |
| D6 | Bartlett 2013 fragments | the 70 fragments of data/nbo/m062x_inputs | SP + wfx + NBO | IQA | Fig. 8b against DFT-IQA | SP, wfx and NBO done (NBO E(2) in Fig. 8b, logs and wfx in `$NPISTAR_WORK/nbo_m062x`); IQA to do |
| D7 | Protein cut-outs | ~100 capped di/tripeptide cut-outs spanning the V^X_ee range and all secondary-structure classes, with H-bonding partners of O(i) | SP + wfx | IQA | Fig. 8e,f in the protein context | to do |
| D8 | Torsion and pucker scans | Ac-Pro-OMe: ω scan (0–180°, 15° steps) and exo ↔ endo path (~10 points), constrained optimizations | opt + wfx per point | IQA, REG | REG over trans ↔ cis and exo ↔ endo | to do |
| D9 | Collagen cut-outs | ~20 capped Xaa-Yaa-Gly cut-outs with interstrand partners from the POG/PPG crystals and the Flp/flp/Clp/clp variants | SP + wfx | IQA | Supplementary Fig. S5; MIQA on Cl (rare in training) | to do |
