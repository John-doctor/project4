# Project 4 · 多模态图文检索（CLIP）

Final project：一个本地跑的小网站 —— **输入英文找照片，上传照片找说明文字**。
后端用 NumPy 实现 OpenCLIP ViT-B-32 的图像塔和文本塔（课程微调权重 `openclip.npz`），
网页是 FastAPI + 原生 HTML/JS，分数柱状图用 Matplotlib。

![文字查询 a panda](screenshots/text_a_panda.png)

## 结果（与课件数字逐项对上）

| 查询 | Top-1 | Top-2 | Top-3 | 10 行全部分数 |
| --- | --- | --- | --- | --- |
| 文字 `a panda` | Row 08 · 0.713 | Row 05 · 0.552 | Row 07 · 0.542 | 0.498 0.536 0.526 0.521 0.552 0.439 0.542 0.713 0.491 0.540 |
| 图片：熊猫照 | Row 08 · 0.812 | Row 02 · 0.587 | Row 10 · 0.582 | 0.554 0.587 0.539 0.513 0.533 0.495 0.516 0.812 0.548 0.582 |

Row 08 = `db[7]`（下标从 0 数）。分数是余弦相似度（两个单位向量的点积），不是概率。

`python -B test.py --check` 输出：
`image/text embeddings agree with teacher FP32 reference` ·
`symmetric CLIP loss = 1.2921941561216954e-05` · 10/10 curated examples PASS。

## 目录

```
├── web_app.py            # FastAPI：/ 、/api/text 、/api/image 、/api/image_index 、/demo/image/{i}
├── web/index.html        # 页面：两个表单 + Top-5 卡片 + 分数柱状图 + 图库条
├── serve.py              # python serve.py -> http://127.0.0.1:8000
├── clip.py               # CLIP：encode_image / encode_text / similarity / contrastive_loss / rank
├── image_encoder.py      # 图像塔（Project 1，TODO-01..06）
├── text_encoder.py       # 文本塔（TODO-07：因果 Transformer + EOT 池化 + 投影 + 归一化）
├── helpers.py            # LayerNorm / GELU / softmax / causal_mask / unit_vector
├── preprocess_image.py   # 短边 bicubic 缩 224 + 中心裁 224 + mean/std 归一化
├── preprocess_text.py    # 原版 CLIP BPE（49,408 词表，SOT/EOT，定长 77）
├── test.py               # 课程入口：--check / --text / --image / --interactive / --output
├── demo_data/            # 10 组图片 + caption/headline（cases.json, data.csv, reference.npz, images/）
├── screenshots/          # 页面截图：home / text_a_panda / image_panda / mobile
├── outputs/              # 报告里的图（ui_pair.jpg, scores.jpg, demo_scores.png）
├── report/               # 报告源文件 main.tex + figs/（Overleaf，XeLaTeX）
├── report.pdf            # 4 页报告
├── requirements.txt      # numpy, Pillow==10.4.0, fastapi, uvicorn, python-multipart, matplotlib
└── web_requirements.txt  # 课程给的网页依赖
```

## 运行

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
python serve.py                  # 打开 http://127.0.0.1:8000
```

`openclip.npz`（课程权重，613,030,292 字节）不入库，放到本目录即可；首次请求读入模型并把
10 张图、10 段文字各编码一次（约 8 秒），之后每次查询约 0.4 秒。

`Pillow` 必须是 `10.4.0`：新版 bicubic 重采样会让图像嵌入偏离参考值，`test.py --check` 会报错。

命令行也照旧可用：

```bash
.venv\Scripts\python -B test.py --check
.venv\Scripts\python -B test.py --text "a panda"
.venv\Scripts\python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
```

## 它怎么工作

1. **一行 4 个字段**：`img` / `text` / `img_feature` / `text_feature`，启动时算好一次。
2. **文字查图**：`encode_text(query)` → 与 10 个 `img_feature` 点积 → `rank(scores)[:5]`。
3. **图片查文**：`encode_image(photo)` → 与 10 个 `text_feature` 点积 → `rank(scores)[:5]`。
4. **分数图**：Matplotlib 给 10 行各画一根柱子，命中的 5 根标红。
5. 网页只负责展示；匹配在服务器里由 `query_feature @ feature` 完成。

## 报告

`report.pdf`（4 页，SZU 模板，指导教师 樊超）；源文件 `report/main.tex` + `report/figs/`，
Overleaf 选 XeLaTeX 编译。报告里配图 `outputs/ui_pair.jpg`、`outputs/scores.jpg`。

## 说明

- `demo_data/`、`preprocess_text.py`、`test.py`、`openclip.npz` 是课程统一发放的原版文件。
- `openclip.npz` 因体积大不入库；`reference.npz` 里只有 10 组参考向量，不是权重。
- 报告文字、网页与文本塔/对比损失（TODO-07..09）的代码在 AI 助手协助下完成，并逐项实跑验证。
