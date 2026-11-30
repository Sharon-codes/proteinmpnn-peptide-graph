# Code and measurements accompanying the ProteinMPNN peptide-graph study

**[Download the complete code and data archive (v1.0.0)](https://github.com/Sharon-codes/proteinmpnn-peptide-graph/releases/download/v1.0.0/JMGM_code_and_data.zip)**. The instructions below use the extracted archive. This branch also provides browsable copies of the analysis scripts.

Sharon Melhi, Amity University, Bengaluru, India. Correspondence: sharonmelhi365@gmail.com. Cite this file set as the supplementary code and data accompanying the manuscript. Please also cite the structural deposits, measurement studies and model used in your analysis (see SOURCES.md). No repository DOI has been assigned in this archive.

## Reproduce the main numbers

Run these commands in the directory containing this README using Python 3.12. The manifest checker uses the standard library. The table and figure checks use NumPy, pandas and SciPy.

```sh
python verify_archive.py --hashes-only
python -m pip install -r requirements.txt
python verify_archive.py
```

The independent checks compare 64 compressed coordinate files with the decompressed hashes recorded for 66 receptor accessions; reconstruct the paired structural statistics from 264 archived evaluations; recompute site-stratified MDMX ranks, five measured VEGF-A ranks and BIM reversal endpoints; check both Scribble template sets; and aggregate all 528 native-pose evaluations across four checkpoints from the order-specific rows. SHA256SUMS.txt checks every file distributed in this archive other than the manifest itself. Rerun on an untouched extract because some original analysis scripts write their output beside their input.

## Run the neural network offline

All four learned weight files and the pinned ProteinMPNN implementation are included. Install a CPU build of PyTorch independently (validation used Python 3.12.14 and torch 2.15.0+cpu). A suitable package index is https://download.pytorch.org/whl/cpu . The other tested Python versions are recorded in requirements.txt. Use an ordinary writable copy of this archive. The setup script expands the single included copy of the primary weight into both historical import paths and verifies its SHA-256. It also copies the canonical implementation and license into the MDMX input path. No data or model downloads are needed after dependencies are installed.

```sh
python prepare_offline.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python check_forward.py
for checkpoint in v_48_002 v_48_010 v_48_020 v_48_030
do
    python jmgm_work/checkpoints/run.py --base peptide_scoring --checkpoint "$checkpoint"
done
python jmgm_work/checkpoints/summarize.py
python jmgm_work/checkpoints/verify.py --base peptide_scoring
```

check_forward.py directly reevaluates the shortest and longest receptor–ligand examples under both poses and both orders and compares scores and graph counts. The four-checkpoint run reevaluates every bound complex, checking that a peptide-only replay constructed from the per-residue retained-neighbor counts has the same permitted edges as the complex subgraph. See jmgm_work/checkpoints/protocol.md for statistic definitions and jmgm_work/checkpoints/checksums.json for the provenance of each model. The checkpoint step writes each output file anew. Original checkpoint training settings differ among the four released files.

## Inputs and model-to-measurement analyses

Paths in the table below are relative to peptide_scoring/. The measured studies are retrospective. PDB accessions, chain labels, crystal copies, substituted sites, background, source libraries and decoding orders are retained in the individual tables. The analyses average technical replicates within biological units as specified in the paper. CSV/CSV.GZ files are machine-readable, and NPZ files contain NumPy arrays.

| Question | Machine-readable inputs and calculation | Outputs |
|---|---|---|
| What changes when a receptor occupies peptide neighbor slots? | msdd_expanded/structures/systems.csv, coordinates/, model_scores.csv; novelty_work/ordering/score.py and counts.py | structure_scores.csv holds both poses and both decoding orders. ligand_neighbor_counts.csv holds residue-level counts. structure_effects.csv and structure_summary.csv are accession summaries. |
| Does the effect persist across four released weights? | jmgm_work/checkpoints/ in the archive root; fixed bound-pose coordinates and two decoding orders | scores/ has a table per weight, all_scores.csv joins order rows, by_complex.csv has accession estimates, checkpoint_summary.csv and checkpoint_comparisons.csv have paired summaries. |
| Can the scores order historical MDMX substitutions and VEGF-A ligands? | msdd_expanded/d_variants/inputs/ (7KJN and published tables); msdd_replication/growth/data/ (7LL9 and patent Fig. 33B); novelty_work/ordering/assay.py, analyze.py and vegf.py | mdmx_by_site.csv; vegf_scores.csv carries all 160 ligand-copy/order/compound rows, vegf_compounds.csv the five experimental units, and vegf_summary.csv the exact permutation analysis. |
| Do BH3 rankings or reciprocal decisions change? | Six source SORTCERY assay replicate files are identified in msdd_expanded/bh3/source_manifest.json. assays.csv.gz and source/replicate_observations.csv.gz preserve the processed measurements. Fixed-template registrations and six coordinate files are included. novelty_work/ordering/ and novelty_work/topchoices/ contain the paired score comparisons. | confirm_scores.csv.gz, confirmation_summary.csv and confirmation_by_library.csv retain the disjoint-sequence results on all three target templates for each scaffold (BIM, 128 initial and 1,146 remaining; PUMA, 128 initial and 206 remaining). matched_BIM_contrast.csv gives the paired BIM BCL-xL minus MCL-1 comparison. topchoices/bridge_coverage.csv, bridge_results.csv and bridge_differences.csv give the paired-decision results and denominators. |
| Can a bound terminal pose carry a Scribble-domain preference? | msdd_expanded/pdz/data/ has human assay records and per-template arrays; novelty_work/placebo/ has scripts and the two alternative beta-PIX PDBs | pose_scores.csv.gz, pose_control_contrasts.csv.gz, pose_control_pairs.csv and pose_control_macro.csv; the betapix/ subdirectory repeats the PDZ1/3 comparison only. |

From the package root, the following commands reproduce primary and disjoint-set graph analyses. They consume the packaged, source-linked baseline likelihood and measurement tables. The MDMX source substitution table includes scores for an analog structure. VEGF-A has five measured compounds and a parent-sequence-matched structure. The paper gives the stereochemical and terminal-chemistry limitations.

```sh
p=peptide_scoring
o=$p/novelty_work/ordering
t=$p/novelty_work/topchoices
python "$o/score.py"
python "$o/counts.py"
python "$o/assay.py"
python "$o/analyze.py"
python "$o/confirm.py"
python "$o/analyze_confirm.py"
python "$o/vegf.py"
python "$t/bridge.py"
```

For the within-library shuffled-count sensitivity, run ordering/profile_null.py. The other paired-decision controls in topchoices/ are generated by crossovers.py and common_component.py. To regenerate the PDZ pose comparison, start from the bundled experimental records and original baseline likelihoods, then run the analysis in this order:

```sh
s=peptide_scoring/novelty_work/placebo
for template in vangl2 betapix
do
    for script in score_cross analyze_cross score_pose analyze_pose pose_controls
    do
        python "$s/$script.py" --template "$template"
    done
done
```

## PDB training-index and release-date checks

The dated exact-entry evidence, eligibility data and source provenance are in msdd_expanded/structures/exposure/. Eligibility means that an entry had at least one chain in the published training pool. The index does not establish which chains the fitted model used during optimization. On the archived rows, 49 of 64 distinct PDB entries were eligible. Read natural_interfaces.csv at the receptor-row level and template_provenance.csv at the PDB-entry level. From the archive root, run python jmgm_work/release_date/stratify.py to reproduce the descriptive release-date split in jmgm_work/release_date/summary.csv. The optional full-index audit requires a separately downloaded August 2021 index, with checksums in msdd_stress/checkpoints/check_training_overlap.py.

## Regenerating the upstream baselines

The coordinate and assay selection tables are frozen inputs for all the above commands. The accompanying source parsers and manifests allow the provenance to be inspected. Full database snapshots and publisher PDFs are linked at their origins, with specific hashes where available. A fresh metadata harvest can differ from the frozen roster because structural databases change.

* Structural baseline: in a working copy, move msdd_expanded/structures/score_rows to a new name and run its reproduce.sh with bash. The command regenerates the bound, translated, distant, blocked-distant and isolated parent tables on the frozen roster; individual saved rows are otherwise reused.
* MDMX baseline: run msdd_expanded/d_variants/score_liao.py then analyze_liao.py. Published tables S1 and S2 are bundled as transcribed CSV files. The optional original-PDF parser extract_liao.py expects the exact publisher SI named in inputs/source_manifest.json and Poppler pdftotext.
* BH3 baseline: msdd_expanded/bh3/score_sortcery.py --population paired --seeds 4401 4402 generates the receptor/peptide scores. To force inference, first rename the unpacked bh3/scores directory in a separate copy. Run analyze_sortcery.py --population paired --seeds 4401 4402 and again with --population subset --seeds 4401 4402. The topchoices/inputs/ copy freezes the same primary paired table as the signed original. The rebuild starts from assays.csv.gz; the optional build_panel.py retrieves the original source files listed in the manifest.
* VEGF-A baseline: msdd_replication/growth/score_patent.py recalculates the frozen historical five-ligand scores and patent_rank.csv from the provided patent entries and 7LL9 coordinates.
* PDZ baseline: msdd_expanded/pdz/score.py and evaluate.py score the packaged coordinate arrays and join results to the holdup records. Only Scribble reciprocal-pose results are reported in the manuscript. The source assay and coordinate parsers are in prepare.py.

For the exact paper rendering use the deposited score tables. Fresh neural-network evaluation on other CPU builds can shift float32 values slightly; recompute in a separate working copy.

## Reproduce figures

Run from the package root. Matplotlib renders vector figures; the figure routines optionally use Liberation Sans. All data plotted in the main figures are provided in jmgm_work/figures/Fig*_data.csv.

```sh
python jmgm_work/figures/make_figures.py --data-root peptide_scoring --out rendered_figures
python jmgm_work/figures/verify_figures.py --data-root peptide_scoring --figures rendered_figures
python jmgm_work/graphical/make_graphical_abstract.py --source-root peptide_scoring --out rendered_graphical
```

## Independent checks added during manuscript revision

For the new BIM decision audit, the input population comprises 1,146 sequence-disjoint BIM variants assayed at three receptors. The strict, replicate-confirmed reversals contain 556 distinct peptides when the three receptor pairs are combined. The script reassembles the scores directly from the stored full, isolated and blocked inputs. It enumerates every eligible within-library comparison and calculates the exact expectation under reassigning each two-receptor score profile as a unit to peptide identities within the same source library and available two-receptor subset. A shared profile permutation preserves the dependence of the two predicted rankings. The calculation is exploratory. The 0.5 and 1.0 kcal/mol thresholds are additional sensitivity analyses that apply the same minimum gap to both replicates of both receptors.

```sh
OPENBLAS_NUM_THREADS=1 python jmgm_work/round2/stats/decision_review.py --data-root peptide_scoring --out reproduced_checks/bim
python jmgm_work/round2/struct/check_structural_claims.py --root . --out reproduced_checks/structure
```

The table `jmgm_work/round2/stats/bim_decisions_by_margin.csv` reports exact numbers of eligible comparisons and correct decisions by receptor pair, score and margin. In `decision_run.txt`, the equal-weight mean of the three reference expectations is 14.70% for B−I and 14.98% for B−G at zero additional margin. The earlier `novelty_work/topchoices/verify.py` also prints a separate single-pair BIM profile-scramble check on the combined initial and remaining sequences. Its numerator, denominator and reference expectation apply to that earlier analysis.

For the original 264 order-by-pose comparisons, ordering/score.py replayed the isolated peptide using the exact intrapeptide adjacency retained by the complex. In a separate pass, ordering/counts.py checked that taking the nearest intrapeptide positions up to each retained count reproduced every directed neighbor set. The four-checkpoint calculation in jmgm_work/checkpoints/run.py explicitly built the masks from those counts before the 528 deposited-pose replay comparisons.

The structural audit provides weight-specific sign comparisons separately in both decoding orders. It also reconstructs ProteinMPNN's virtual Cβ using the released backbone geometry formula and compares it with the deposited Cβ carried into the same coordinate frame, before and after reflection. Distances are in ångströms. `virtual_cbeta_residues.csv` holds the individual, coordinate-resolved comparisons; `virtual_cbeta_summary.csv` gives their distribution for each partner and frame. These two tables assess geometric representation on 7KJN and 7LL9. `checkpoint_signs_by_decoding_order.csv` instead uses the separate 66-accession, natural-complex cohort.

The default verifier re-executes these two scripts against the archive inputs and compares their regenerated CSV files with the archived tables using numeric tolerances. It writes the new outputs to a temporary directory.
