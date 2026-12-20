# Project 4 · 多模态图文检索（CLIP）

Report, assets and the shared image tower for the multi-modal text/image
retrieval project. The model puts a photo and a caption into one 512-dimensional
space; the demo page encodes a text query with the text encoder and compares it
with every stored row's image feature (and the reverse for an image query).
Score = dot product of two unit vectors.

The image encoder here (`image_encoder.py`, `helpers.py`, `preprocess_image.py`,
`runtime.py`, `config.json`) is the Project 1 implementation reused unchanged.
The text encoder, the `openclip.npz` weights and the demo page were part of
the course starter package and are **not** in this repository (see *What is not
here* below).

## Layout

```
project4/
├── report/                 # XeLaTeX report (SZU template)
│   ├── main.tex
│   └── figs/               # ui_pair.jpg, scores.jpg (copied from outputs/)
├── report.pdf              # 4 pages, compiled on Overleaf (XeLaTeX)
├── outputs/
│   ├── ui_pair.jpg         # two-frame screenshot: text query + image query
│   ├── scores.jpg          # the 10-row score lists from the slides
│   ├── demo_scores.png     # regenerated bar chart of the same ten scores
│   └── demo_notes.txt      # where each figure comes from
├── assets/
│   ├── images/             # image_01..10.jpg (Project 1 assets)
│   ├── images.json         # id / path / sha256 / source_url
│   ├── manifest.json
│   └── gallery/            # frames from the course recording (ui states)
├── image_encoder.py        # Project 1 image tower (reused)
├── helpers.py              # LayerNorm, GELU, softmax, causal_mask, unit_vector
├── preprocess_image.py     # resize/crop 224, mean/std normalize
├── runtime.py              # read_json / load_weights / image_records
├── config.json             # OpenCLIP ViT-B-32 geometry (width 768, 12 layers)
└── requirements.txt
```

## Reproduce

```bash
python -m pip install -r requirements.txt
```

* **Figures** – `outputs/ui_pair.jpg` and `outputs/scores.jpg` are frames of
  the course recording; `outputs/demo_scores.png` is redrawn with matplotlib
  from the ten numbers in the slides (not run by any script in this repo, it
  is a static artefact).
* **Report** – upload `report/main.tex` and `report/figs/` to
  Overleaf, compiler **XeLaTeX** (the template uses `xeCJK`; fonts Noto Serif
  CJK SC). Copy `outputs/ui_pair.jpg` and `outputs/scores.jpg` into
  `report/figs/` first if you rebuild from scratch.
* **Image tower** – needs `weights/image_encoder.npz` (326 MB, git-ignored):
  `runtime.load_weights()` reads `config.json` → `weights/image_encoder.npz`.
  Without that file the scripts import but cannot run forward.

## What the numbers mean

From the slides, with `a panda` as the text query and the panda photo as the
image query, over the ten rows (row 08 = the panda):

| Query | Top score (row 08) | Runner-up | Winner margin |
| --- | --- | --- | --- |
| text `a panda` | 0.713 (0.713279) | 0.552 (row 05) | 0.161 |
| panda photo | 0.812 (0.811886) | 0.587 (row 02) | 0.225 |

Text scores `[0.498265, 0.535833, 0.526447, 0.521437, 0.552321, 0.439296,
0.541862, 0.713279, 0.490946, 0.539827]`; image scores `[0.553649, 0.586683,
0.538913, 0.513099, 0.533113, 0.494851, 0.516152, 0.811886, 0.547858,
0.582044]`. Ranking is `np.argsort(scores)[::-1]`; `model.rank(scores)[:3]`
returns the top three indices. With 20,000 images accuracy drops to about
0.57–0.63, which is why the page is a small hand-picked gallery.

## What is not here (course starter, not redistributed)

The starter zip (`project4-学生版.zip`) is not included, so the repository
carries only what was actually produced and verified:

* `text_encoder.py` – the text tower (token embedding + causal transformer).
* `main.py` – the FastAPI/Uvicorn page that serves the two search boxes.
* `openclip.npz` – the paired image/text checkpoint. Only the image half was
  available (Project 1), and the scores above come from the course checkpoint;
  they are **not** reproduced by code in this repository.
* no `test.py` / `check.py` for the text side.

The report describes the full pipeline (encode → score → top-3, one row = four
fields) as demonstrated in the course recording; the code for the text half
is the missing piece above.

## Submission notes

* Report: repo-root `report.pdf` (4 pages, SZU template, 指导教师 樊超);
  source `report/main.tex` + `report/figs/`.
* Repo: <https://github.com/John-doctor/project4> — figures under `outputs/`,
  report source under `report/`.
* AI assistance: the report text, the figure crops and the chart regeneration
  were prepared with an AI assistant; the image encoder, preprocessing and
  helper code are from the Project 1 (student) submission.
