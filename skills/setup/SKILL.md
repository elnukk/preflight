---
name: setup
description: Create the Preflight study file (preflight.yaml) for this project, pre-filled from the code.
argument-hint: "[script-or-sbatch]"
disable-model-invocation: true
---

Set up Preflight for this project: $ARGUMENTS

The study file `preflight.yaml` is the one file the researcher edits. Make it as complete as you can from the code so
they only have to check it, not write it.

1. **Find the project.** Use the folder of the given script or sbatch file, else the current directory. If a study
   file already exists (`preflight.yaml`, or the older `.preflight/study.yaml`), read it, say what is filled in and
   what is missing, and stop unless the researcher asks for changes.
2. **Read the code.** Read the training script, any sbatch file and any config file it loads. Find:
   - the result files the script writes (for example `results/metrics.json`) and the numbers in them;
   - what the experiment does, in one sentence;
   - choices that usually must not change for the results to stay comparable (the model, the dataset or split,
     epochs, batch size, learning rate, seed, numerical precision). Only list what the code actually sets.
3. **Write the file** with `init_study`: `name` (the folder name unless the code names the study), `goal`,
   `outputs` with each result number and a starting tolerance (`"0.1%"` for losses and accuracies unless the code
   or the researcher says otherwise), and `must_not_change`. Leave `budget` and the cluster prices at their defaults.
4. **Tell the researcher**, in a few plain sentences: where the file is, what you filled in and why, which values are
   guesses they should check (always the tolerances and cluster prices), and that they can edit the file directly at
   any time. Do not ask a list of questions; the file is the place to answer them.
