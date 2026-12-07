# Hinger game and ASL letter recognition

CMP-6058A Artificial Intelligence, Coursework 001  
Group B11 — 100391384, 100393258, 100500790

The project has two runnable parts. Tasks 1–3 implement the Hinger board, search agents and keyboard game. Tasks 4–7 use the group's ASL photos to extract hand landmarks, prepare a labelled dataset and compare three classifiers. Task 8, which would use a predicted letter to play a move, is unfinished in this version.

## 1. Set up Python in PowerShell

Extract the code ZIP first. Open PowerShell in the folder containing this README, `a3_game.py` and the `data` folder. All commands below use that folder as their working directory. The group used 64-bit Python 3.12.10 on Windows.

```powershell
python --version
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install "mediapipe==1.3.0" "matplotlib==3.11.2" "numpy==2.5.5" "scikit-learn==1.9.1"
```

Use Python 3.12 for the first two commands. If Windows has several versions and the Python launcher is installed, use `py -3.12 -m venv .venv` to select it. The remaining commands use the environment directly. Set `$python` again if you open a new PowerShell window. Only package installation needs internet access. The hand landmark model is included as `hand_landmarker.task`.

## 2. Run the game and check the supplied dataset

```powershell
& $python a1_state.py
& $python a2_agent.py
& $python a3_game.py
& $python data_loader.py
```

| Entry point | What to expect |
| --- | --- |
| `a1_state.py` | Checks board operations, connected regions and hingers. Prints `Task 1 completed.` |
| `a2_agent.py` | Exercises minimax, alpha–beta pruning and Monte Carlo tree search. Prints `Task 2 completed.` |
| `a3_game.py` | Runs scripted games and checks the score, illegal moves, resignation and human input. Prints `Task 3 tests passed.` |
| `data_loader.py` | Reads `data/prepared.csv`. Reports 746 samples, 64 numerical inputs, 26 letters, 597 training samples and 149 test samples. |

**Play a game.** Run the following command for a full board with a human first player and an alpha–beta opponent. Type a letter from A to Y to remove a counter. The letters run left to right across each row, starting with A at the top left. Enter Z to resign. An illegal move ends the game.

```powershell
& $python -c "from a3_game import State, Agent, play; play(State([[1]*5 for _ in range(5)]), None, Agent('Computer'))"
```

## 3. Train and evaluate the classifiers (Task 7)

You can run Task 7 immediately using the supplied `data/prepared.csv`. Run the complete three-classifier comparison with the following command.

```powershell
& $python training_and_optimisation.py
```

For a shorter demonstration, run `& $python training_and_optimisation.py decision_tree`. The other accepted names are `knn` and `random_forest`. Each run writes to `results/` beside the script. A single-classifier run replaces the combined summary and comparison plot with that run's results. Use a separate extracted copy if you want to keep the submitted results available for comparison.

The loader splits the data by letter with seed 42. The training script compares default settings with a grid of hyperparameters using five-fold stratified cross-validation on the training set. It selects settings by macro F1, refits each classifier on the full training set and evaluates it on held-out photos. `knn.py` implements k-NN using the Python standard library. The Decision Tree and Random Forest use scikit-learn. `evaluation.py` computes the shared metrics.

| Output | Contents |
| --- | --- |
| `results/metrics/` | Cross-validation grids for each classifier and `summary.csv` with training and test metrics. |
| `results/plots/` | Class distribution, tuning plots, test confusion matrices and `final_comparison.png`. |
| `results/models/` | Fitted models saved as `knn.pkl`, `decision_tree.pkl` and `random_forest.pkl`. |

## 4. Reproduce the dataset from the photographs (Tasks 4–6)

**Photo layout.** Extract the submitted photo collection. Set `$photos` to the folder directly containing the three signer folders. For example, if you place them inside a folder named `photos` beside this README, use the following path.

```powershell
$photos = ".\photos"
```

```text
photos/
  ASL_100391384_resized/A/100391384_A_1.jpg
  ASL_100393258_resized/A/100393258_A_1.jpg
  ASL_100500790_resized/A/100500790_A_1.jpg
```

Each signer folder contains subfolders A–Z, each with ten 256 × 256 JPEGs. This gives 780 photos. Task 4 is the group's photo collection and labelling step.

**Task 5. Extract landmarks.** Keep `hand_landmarker.task` beside `plot_landmarks.py`. The following command writes a new raw CSV using a different name from the supplied data.

```powershell
& $python plot_landmarks.py --root $photos --output .\raw_rebuilt.csv
```

Each row contains the filename, folder label and 63 values from 21 landmarks. A missed detection produces 63 zeros. The submitted run processed 780 photos, detected 746 hands and missed 34.

**Task 6. Clean and transform.** For the code ZIP, place the submitted raw CSV at `data/cw_data.csv`. If working from a checkout without that file, replace `.\data\cw_data.csv` with `.\raw_rebuilt.csv` to use your own extraction. Choose a new or empty output folder for each run.

```powershell
& $python prepare_data.py .\data\cw_data.csv --out .\task6_run
```

The script checks filenames, labels, coordinates and duplicate poses. It centres each retained hand on its wrist, scales by the wrist-to-middle-knuckle distance and adds four thumb-to-fingertip distances. The single-header `task6_run/prepared.csv` contains 67 features plus filename and label. The loader drops the three constant wrist coordinates to give 64 predictors. The script also saves the two-header reading copy `prepared_named.csv`, exclusion reasons, counts, ranges, review flags and `task6.png`.

Task 7 always reads `data/prepared.csv`. To train on a newly generated dataset, use a separate copy of the project and copy `task6_run/prepared.csv` to `data/prepared.csv` in that copy.

**Inspect the landmarks visually.** The first command opens the default detected/missed O comparison. Close the plot window to return to PowerShell. The second saves figures to the Task 6 folder created above, using its `review.csv` to identify flagged poses. Use the same raw CSV as the preparation run.

```powershell
& $python review_landmarks.py --root $photos --csv .\data\cw_data.csv
& $python review_landmarks.py --root $photos --csv .\data\cw_data.csv --examples .\task6_run
```

The saved figures include `detection.png`, `framing_review.png` and `features.png`. The submitted data also produces `size_review.png`. To view a particular photo interactively, add its filename, for example `100393258_P_1.jpg`, to the first command.
