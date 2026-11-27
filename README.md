# <project-name>: Egyptian Arabic Hate Speech Classification

> TEMPLATE: replace every TODO. This is the AIE231 Neural Networks course project (spec section 6.1).

## 1. Problem statement
TODO: one paragraph. Who the user is, what the model predicts (5 classes: Neutral, Offensive, Sexism, Racism, Religious Discrimination), and what a wrong prediction costs. State the primary metric (macro-F1) and why.

## 2. Dataset
- Source: https://huggingface.co/datasets/IbrahimAmin/egyptian-arabic-hate-speech
- Licence: MIT. Cite: TODO (dataset authors + paper https://doi.org/10.1109/esolec54569.2022.10009167).
- Official splits: train 6,535, test 1,634. TODO: validation is cut from train (state ratio and seed).
- TODO: data collection / ethics note (see report section 8).

## 3. Final results (test set, mean +/- std over 3 seeds)
| Model | Accuracy | Macro-F1 | Params | Train time | Seeds |
|---|---|---|---|---|---|
| Majority baseline | TODO | TODO | n/a | n/a | n/a |
| Learned baseline | TODO | TODO | TODO | TODO | TODO |
| Model A (SimpleRNN) | TODO | TODO | TODO | TODO | TODO |
| Model B (LSTM) | TODO | TODO | TODO | TODO | TODO |
| Model C (GRU) | TODO | TODO | TODO | TODO | TODO |

## 4. Setup
```bash
git clone <repo-url> && cd <project-name>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 5. Get the data
```bash
python data/download_data.py
```

## 6. Train
```bash
python -m src.train --config configs/template.yaml
```
TODO: confirm this command once src/train.py is implemented.

## 7. Evaluate (reproduces the final model's test metrics)
```bash
python -m src.evaluate --config configs/final.yaml
```
TODO: create configs/final.yaml; confirm command.

## 8. Run the demo
```bash
python app/app.py
```
TODO: confirm command.

## 9. Repository layout
See the tree in the course spec, section 6.1. Notebooks import from `src/`; they hold no pipeline logic.

## 10. Team
TODO: member, work package, files, experiments run (also goes in the report).
