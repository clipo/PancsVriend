# 06 — Statistical methodology of the paper's ordering table (pointer)

The note itself is `STATISTICAL_METHODOLOGY.md` at the repo root (added by
doctor-duus in 1fe75fb, 2026-11-16); it is not copied here so there is one
version. The code it describes is `analysis_tools/paper/compute_scenario_orderings.py`
(the copy in `analysis_tools/ccs2026_presentation/` is byte-identical since
2026-11-27 and runs the same paired test on the presentation's runs; its
earlier Welch outputs are in `_welch_outputs_before_2026-11-27/` there).

> **Status (2026-11-27).** The paper's ordering table now uses a paired t-test
> on run-by-run differences (run k shares its seed and initial grid across
> scenarios; the script checks the pairing before testing), Holm over the 3
> headline pairs per model (15 in the six-scenario CSV), and '<' needs Holm
> p < 0.01 and |d| >= 0.2, with d = gap / pooled run-to-run SD. The note and
> the paper's methods paragraph say the same. On the 10,000-step rerun the
> switch from Welch changed no symbol in either table (every pair whose
> verdict moved has |d| <= 0.034). Since 2026-12-01 the cross-model stage,
> the ranking tables, rank stability (without the Holm step) and "above random" use the same
> standard (Holm p < 0.01 AND |d| >= 0.2; families in
> STATISTICAL_METHODOLOGY.md); the marginal `≤` class and the bump-chart gap
> bars are gone. Open with co-authors (the paper's red-text question): whether to
> keep the |d| >= 0.2 rule as a stated judgment call, and how to describe
> Granite / Mistral / Phi.
>
> **2026-12-08 (user decision): DI's size floor is one agent's move.** For the
> dissimilarity index, '<' / solid / above random now need a gap (or mean
> change) of at least 1/160 = 0.00625 instead of |d| >= 0.2: a move changes D
> by exactly 0 or 1/160 at every state (two tract terms change by ±1/160 each;
> verified by enumerating every move on random and converged grids), so a gap
> below 1/160 is less than one agent's move per run. d = 0.2 was 0.0067 to
> 0.021 in D depending on the model's run-to-run spread. The other six
> metrics keep |d| >= 0.2 (`above_random.size_ok`). The change is one commit;
> reverting it restores |d| >= 0.2 for D.
>
> Open question for the co-authors (2026-12-08): the size of the Holm family. The paper's table corrects over its 3 headline pairs, but the simulations cover all six contexts (15 pairs); which family the paper should use is not decided, and the code is unchanged until it is.
