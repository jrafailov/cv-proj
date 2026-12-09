# Report

The final report, 4 to 9 pages excluding references.

    cd report
    latexmk -pdf main.tex

- Each section is its own file under `sections/`. The blue note at the top of a section names its owner.
- Red notes are things still to write. Set `\drafttrue` to `\draftfalse` in `main.tex` and every note disappears.
- Figures are read from `report/figures/`. Copy them there from the figure scripts' output. A figure that is not there yet shows as a labelled box, so the report always builds.
- Numbers go in `numbers.tex` as macros, written by a script after the freeze. Do not type a result into the text by hand.

| Section | Owner |
| --- | --- |
| Introduction and hypotheses, models and training, distillation, limitations and deviations, roles | Johnathan |
| Data, the shortcut and the rebuild | Will |
| Evaluation, damage, results figures and error analysis | Maryam |
| Cost, the reference model and Figure 6 | Pranaav |
| Agent Log | Everyone, one paragraph each |
