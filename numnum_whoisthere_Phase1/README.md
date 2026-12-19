# NumNum ... Who is there?

Handwritten digit recognition on MNIST: data exploration, five tuned and compared classifiers,
a class balance study, a documentation PDF, and a drawing app where every model votes.

## Run

    pip install -r requirements.txt
    python app.py              # then open http://127.0.0.1:7860

The first run downloads MNIST, trains everything and writes `documentation.pdf`. Allow
20 to 40 minutes. If it is interrupted, run the same command again: it continues from the
last finished step. Later runs start straight away.

On the drawing canvas, click the brush icon on the left if the pointer does not draw.

    python app.py --quick      # 2-minute trial on a small subset (not real results)
    python app.py --retrain    # start training from nothing
    python study.py            # training and documentation only, no app

Offline: set `MNIST_LOCAL_DIR` to a folder holding the four MNIST files.

## Before you hand it in

Put your names in `TEAM_MEMBERS` in `config.py` and run `python study.py`. This rewrites
`documentation.pdf` without retraining (if results are already saved on your computer).

## Files

| File | What it does |
|---|---|
| `config.py` | all settings |
| `data.py` | loading, exploration, cleaning, preprocessing |
| `models.py` | every model, as pipelines |
| `study.py` | tuning, evaluation, class balance, training |
| `insights.py` | explanations built from the results |
| `report.py` | documentation PDF |
| `app.py` | the app |
| `ui_views.py`, `ui_study.py`, `ui_style.py`, `ui_content.py` | what the app shows |

Changing a setting, `data.py`, `models.py`, `study.py` or the scikit-learn version retrains
the models the next time you run.
