"""Project 4 web app: search photos by words, search words by photo.

Run:  python -m uvicorn web_app:app --port 8000
Then open http://127.0.0.1:8000
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import base64
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / 'demo_data'
WEB = ROOT / 'web'

app = FastAPI(title='Project 4 · Multimodal retrieval')
_state = {}


def state():
    """Load the model and encode the ten gallery rows once, on first request."""
    if 'model' not in _state:
        from clip import CLIP
        model = CLIP()
        with (DEMO / 'cases.json').open(encoding='utf-8') as f:
            gallery = json.load(f)['gallery']
        images = np.concatenate([model.encode_image(DEMO / row['image']) for row in gallery])
        texts = model.encode_text([row['text'] for row in gallery])
        _state.update(model=model, gallery=gallery, images=images, texts=texts)
    return _state


def score_chart(scores, top):
    """One bar per gallery row; the returned hits are drawn in red. Returns PNG bytes."""
    scores = np.asarray(scores, dtype=float)
    top = [int(i) for i in top]
    top_set = set(top)
    x = np.arange(1, len(scores) + 1)

    fig, ax = plt.subplots(figsize=(9.6, 2.35), dpi=150)
    fig.patch.set_facecolor('#101622')
    ax.set_facecolor('#101622')

    # soft spotlight behind the winner
    best = max(range(len(scores)), key=lambda i: scores[i])
    ax.bar(x[best], scores[best] + 0.04, width=0.94, color='#ff5a60', alpha=0.10, zorder=1)

    colors = ['#ff5a60' if i in top_set else '#2f4259' for i in range(len(scores))]
    bars = ax.bar(x, scores, color=colors, width=0.62, zorder=3)
    for bar, value, i in zip(bars, scores, range(len(scores))):
        is_top = i in top_set
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.014, f'{value:.3f}',
                ha='center', va='bottom', fontsize=8.2,
                color='#ffe1e2' if is_top else '#6f86a0',
                fontweight='bold' if i == best else 'normal')

    ax.set_xticks(x)
    ax.set_xticklabels([f'Row {i:02d}' for i in x], color='#93a7bd', fontsize=8.6)
    ax.tick_params(axis='both', length=0)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(['0', '0.2', '0.4', '0.6', '0.8'], color='#5d7390', fontsize=8.2)
    ax.grid(axis='y', color='#1d2a3c', linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#26374d')
    ax.set_ylim(min(0.0, float(scores.min()) - 0.04), float(scores.max()) + 0.10)
    ax.set_ylabel('cosine score', color='#5d7390', fontsize=8.8, labelpad=8)
    fig.tight_layout(pad=0.6)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def payload(kind, query, scores, top):
    s = state()
    hits = []
    for rank, idx in enumerate(top, 1):
        i = int(idx)
        row = s['gallery'][i]
        hits.append({
            'rank': rank,
            'index': i,
            'row': f'Row {i + 1:02d}',
            'score': round(float(scores[i]), 3),
            'caption': row['caption'],
            'headline': row['headline'],
            'image': f'/demo/image/{i}',
            'url': row['url'],
        })
    return {
        'kind': kind,
        'query': query,
        'hits': hits,
        'scores': [round(float(v), 3) for v in scores],
        'chart': 'data:image/png;base64,' + base64.b64encode(score_chart(scores, top)).decode('ascii'),
    }


@app.get('/', response_class=HTMLResponse)
def home():
    return (WEB / 'index.html').read_text(encoding='utf-8')


@app.get('/api/gallery')
def gallery():
    s = state()
    return [{
        'index': i,
        'row': f'Row {i + 1:02d}',
        'image': f'/demo/image/{i}',
        'caption': row['caption'],
        'headline': row['headline'],
    } for i, row in enumerate(s['gallery'])]


@app.post('/api/text')
def search_text(query: str = Form(...)):
    query = query.strip()
    if not query:
        return {'error': '请输入要搜索的文字'}
    s = state()
    q = s['model'].encode_text(query)[0]
    scores = s['images'] @ q                      # [10] cosine scores
    top = s['model'].rank(scores)[:5]
    return payload('text', query, scores, top)


@app.post('/api/image')
async def search_image(file: UploadFile = File(...)):
    s = state()
    data = await file.read()
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Exception:
        return {'error': '这个文件不是图片，换一张试试'}
    suffix = Path(file.filename or 'query.jpg').suffix or '.jpg'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        q = s['model'].encode_image(tmp_path)[0]
    finally:
        os.unlink(tmp_path)
    scores = s['texts'] @ q                       # [10] cosine scores
    top = s['model'].rank(scores)[:5]
    return payload('image', file.filename or 'uploaded image', scores, top)


@app.post('/api/image_index')
def search_image_index(index: int = Form(...)):
    """Same as /api/image but reuses the encoded gallery row (click on the strip)."""
    s = state()
    i = int(index)
    if not 0 <= i < len(s['gallery']):
        return {'error': '没有这一行'}
    scores = s['texts'] @ s['images'][i]
    top = s['model'].rank(scores)[:5]
    return payload('image', 'Row %02d' % (i + 1), scores, top)


@app.get('/demo/image/{index}')
def demo_image(index: int):
    s = state()
    return FileResponse(DEMO / s['gallery'][index]['image'], media_type='image/jpeg')
