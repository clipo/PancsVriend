# Post-meeting plan (Nov 17)

Agreed after the Nov 17, 2026 meeting with Andreas. Due dates are assigned,
not hard deadlines, except that step 1 must be ready for the Tue Nov 24
meeting. After each step, a results summary goes to the group (Andreas,
Mahinur, Yixin, Nency, cc Chris) for them to see and verify. The 5-step
no-movement stop rule is settled and stays as it is.

## Step 1 — raw data (ready by Tue Nov 24)

- [x] **1a. Race (white/black) rerun with the corrected label.** Done (Phase
  A, all nine models, results in `value_functions/results/race_label_fix/`).
  - [x] Phase B go-ahead given Nov 17: `race_white_black` now is the
    corrected 'white family' table for all nine models and in all three
    scenario files; the old tables are archived under
    `value_functions/results/llm_logprob/_archive_race_middle_class/`. The
    changes are on master, uncommitted.
  - [ ] Still on the old label until redone: the race part of the sanity
    census, the per-model validation verdicts and the date-sensitivity study
    (GPU pass), and every existing run's race results (step 1c). (2026-11-27:
    the run results are redone with the corrected label in step 1c; the
    census, validation and date-sensitivity parts not checked.)
    (2026-12-08: checked. The race census was re-drawn and the per-model
    validation redone Nov 17-18; goodness of fit PASS 9/9. The
    date-sensitivity race tables were replaced Nov 17, but its per-date
    simulations and report were not rerun.)
- [x] **1b. OLMo run-length check.** Run OLMo past the current 1,000-step cap
  and find the step count where the dissimilarity index stabilizes; that
  becomes the new maximum steps for all runs. **By Nov 21.** Done: OLMo's
  ordering settles by about step 1,500 and its racial and ethnic indices level
  off near 0.69 by steps 4,000-5,000 (10,000-step check, Nov 17-23); maximum
  set to 10,000 steps (decided Nov 23).
- [x] **1c. Rerun all models and contexts with that maximum.** **By Nov 23.**
  Done Nov 27: all nine models x six contexts x 10,000 runs at 10,000 steps,
  corrected race label, all pipeline stages, in
  `experiments_with_llama_cpp/production_max_steps_10000_r2/`; fast-path
  runs checked bit for bit against the reference simulation; paper ordering
  table and slides table regenerated from it.

## Then, week by week

- [ ] **2. Significance testing.** Paired vs Welch, Holm over 3 or 15 context
  pairs, keep or drop the d >= 0.2 cutoff. **By Dec 1.** (2026-11-27: script and
  methods paragraph switched to paired t, Holm over 3 pairs; the d >= 0.2 cutoff
  is kept and still open with co-authors. 2026-12-08, user decision: for DI
  the d cutoff is replaced by one agent's move, |gap| >= 1/160; the other
  metrics keep d >= 0.2.)
  - [ ] **OPEN, for the collaborators: Holm family size.** The paper's table
    corrects over its 3 headline pairs (Economic, Political, Racial), but the
    simulations cover all six contexts (15 pairs). Decide which family the
    paper reports. Nothing changes until then (user, 2026-12-08).
- [ ] **3. Prompt robustness.** **By Dec 8.**
- [ ] **4. Temperature robustness.** **By Dec 15.**
- [ ] **5. Tract-size robustness.** Recompute the dissimilarity index with
  tracts of different dimensions. The values will change; the test is whether
  the order of the social contexts stays the same. **By Dec 22.**
- [ ] **6. Log-prob extraction as a separate paper?** Evaluate whether the
  log-prob binary-choice extraction could be a separate paper, and how to
  validate it (includes the literature search on novelty). **By Jan 5.**

---

# TODO: Journal of Economic Interaction and Coordination Submission

## Key Submission Requirements (from JEIC-submission-guidelines.txt)

### Manuscript Format
- **LaTeX preferred** (use Springer Nature LaTeX template)
- **Double-blind peer review** - remove all author identifying information from manuscript
- **Abstract**: 150-250 words, no undefined abbreviations
- **Keywords**: 4-6 keywords for indexing
- **JEL codes**: Required (see https://www.aeaweb.org/econlit/jelCodes.php?view=jel)

### Citations and References
- **Citation style**: Author-year format (Thompson 1990)
- **Reference list**: Alphabetical by first author, include DOIs as full links
- **Journal abbreviations**: Use ISSN standard abbreviations

### Figures and Tables
- **Figures**: EPS for vector graphics, TIFF for halftones, minimum 300 dpi
- **Color**: Free online, contribution required for print
- **Captions**: Descriptive, begin with "Fig." in bold

### Required Statements
- **Competing Interests**: Must declare financial/non-financial interests
- **Data Availability Statement**: Required for all original research
- **Author Contributions**: Recommended for transparency

## High Priority Tasks

1. ✅ **Review submission guidelines** - COMPLETED

2. ✅ **Format manuscript using Springer template** - COMPLETED
   - Created new file: `schelling_llm_paper_springer.tex`
   - Uses `sn-jnl.cls` document class with `sn-basic` bibliography style
   - Follows double-blind peer review format (no author names in manuscript)
   - Includes proper JEL classification codes for economics journal
   - Abstract within 150-250 word limit
   - Contains required Declarations section

3. ✅ **Prepare manuscript content** - COMPLETED
   - ✅ Abstract written (189 words, within 150-250 limit)
   - ✅ References compiled in author-year format with DOIs (`references.bib`)

....

4. NOw I want ot make an Overleaf version
	I want to make a new GitHub project of Schelling Paper
	
	I want to include the tex file from Nency
		
		
	
	I will put the files to export there into
		export_to_overleaf
	
	AND THEN zip that and give it to overleaf
	
	I am putting it in 
		llm_schelling_paper_submit_JEIC/
	

....


4. **Prepare submission materials**
   - Write cover letter explaining research contribution and fit to journal scope
   - Prepare supplementary materials (code, data, additional results)

5. **Submit manuscript**
   - Complete journal's online submission system and upload all materials

## Files Created

- `schelling_llm_paper_springer.tex` - Main manuscript file formatted for JEIC
- `references.bib` - Bibliography with 13 references in journal format
- Copy required template files: `sn-jnl.cls`, `sn-basic.bst` from `sn-article-template/`

## Open methods items (added 2026-11-16)

- **Capped runs / non-stationary finals — state as a limitation.** `max_steps`
  stays 1000 and a run's final value is its value at the last simulated step.
  Most Olmo runs hit the cap (only 8.2% of political runs meet the stopping
  criterion) and Olmo's racial and ethnic indices are still rising at step
  1,000, so Olmo's Racial < Political ordering rests on non-stationary finals.
  DeepSeek racial is the other case (0.2% of runs meet the criterion). Needs
  an explicit sentence in the Model section (definition of "final") and in the
  Olmo results / Discussion (limitation). See methods_docs/05 caveat 7.

- ✅ **Question for the meeting (capped runs).** Do we (a) state the cap as a
  limitation and keep Olmo's Racial < Political ordering as reported, (b)
  report the ordering only for model-context pairs that reach the stopping
  criterion, or (c) revisit longer runs for Olmo and DeepSeek-racial only?
  The draft now carries a placeholder limitation sentence (Discussion,
  "Limitations").
  Resolved (Nov 23-27): option (c), extended to all models: every model was
  rerun at 10,000 steps. OLMo's Economic < Racial < Political ordering is the
  same as at 1,000 steps; its indices plateau by steps 4,000-5,000.

- **Question for the meeting (what "≈" means in the ordering table).** The
  table's "≈" comes from an effect-size floor (Cohen's d < 0.2), not from a
  significance test: every such pair is a judgment call that the gap is too
  small to matter, and most are statistically significant at n = 10,000
  (Gemma political vs economic: gap 0.010, d = 0.17, p = 3e-82). The paper
  must say so. To settle with colleagues: (1) Welch (the script until 2026-11-27, now paired) vs
  paired t by run number (our 2026-09-05 rule; colleagues running their own
  tests need to use the same one); (2) keep the d >= 0.2 floor as a stated
  judgment, or report significance and effect size separately; (3) whether
  Granite / Mistral / Phi can still be called "context-insensitive" with "no
  significant differences". The draft now has a "Statistical Comparisons"
  subsection describing the current procedure and a red question block for
  co-authors.

## Check later (added 2026-11-27)

- **Random line in the all-models context figure.**
  `figs/segregation_by_context_all_models.pdf` (in the main paper) draws its
  random-placement line at about 0.106, but its caption says 0.125. No script
  in the repo makes this figure; find where it was made and redraw it with
  the line at 0.1254 (`DissimilarityIndex.random_baseline`).

- **Slides' sorted plots.** The copies in `pres/pics/*_segregation_sorted.png`
  still show the random line at 0.106; replace them with the fixed versions
  (`analysis_tools/paper/sorted_plots/`, line at 0.125).
