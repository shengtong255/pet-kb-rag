"""RAG 核心：切分、向量化、混合检索、生成（可插拔）。"""
import os, re, json, glob, math
import numpy as np

KB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'kb')
INDEX_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'index')
MAX_CHARS = 380
OVERLAP = 80
SYNONYMS = {
    '晾': '晾晒', '洗': '洗涤', '码': '尺码', '退': '退换', '量': '测量',
    '包邮': '运费 包邮', '发货': '发货 时效', '掉色': '掉色 洗涤', '纽扣': '配件 误食',
}


def load_docs():
    docs = []
    for path in sorted(glob.glob(os.path.join(KB_DIR, '*.md'))):
        raw = open(path, encoding='utf-8').read().strip()
        title = raw.split('\n', 1)[0].lstrip('# ').strip()
        docs.append({'path': path, 'doc': title, 'text': raw})
    return docs


def split_sentences(text):
    parts = re.split(r'(?<=[。！？；\n])', text)
    return [p.strip() for p in parts if p.strip()]


def chunk_doc(doc):
    """按二级标题切分，超长再按句子切，保留重叠。"""
    lines = doc['text'].split('\n')
    sections, cur_title, buf = [], '概述', []
    for line in lines[1:]:
        if line.startswith('## '):
            if buf:
                sections.append((cur_title, '\n'.join(buf)))
            cur_title, buf = line[3:].strip(), []
        elif line.startswith('# '):
            continue
        else:
            buf.append(line)
    if buf:
        sections.append((cur_title, '\n'.join(buf)))

    chunks = []
    for sec, body in sections:
        body = body.strip()
        if not body:
            continue
        if len(body) <= MAX_CHARS:
            chunks.append({'doc': doc['doc'], 'section': sec, 'text': body})
            continue
        sents, buf, size = split_sentences(body), [], 0
        for s in sents:
            if size + len(s) > MAX_CHARS and buf:
                chunks.append({'doc': doc['doc'], 'section': sec, 'text': ''.join(buf).strip()})
                tail = ''.join(buf)[-OVERLAP:]
                buf, size = [tail], len(tail)
            buf.append(s)
            size += len(s)
        if buf:
            chunks.append({'doc': doc['doc'], 'section': sec, 'text': ''.join(buf).strip()})
    return chunks


class DenseEncoder:
    """优先用本地 bge 小模型，不可用时回退 TF-IDF 字符向量。"""

    def __init__(self, model_name='BAAI/bge-small-zh-v1.5'):
        self.backend, self.model = 'tfidf', None
        local = os.path.join(os.path.dirname(KB_DIR), 'models', 'bge-small-zh')
        if os.path.isdir(local):
            model_name = local
        if os.environ.get('RAG_EMBED', 'auto') != 'tfidf':
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(model_name)
                self.backend = 'bge'
            except Exception as exc:  # 无模型或下载失败
                print(f'[warn] 向量模型不可用，回退 TF-IDF：{type(exc).__name__}')
        self.vec = None

    def fit(self, texts):
        if self.backend == 'bge':
            self.vec = None
            return self.encode(texts)
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), min_df=1)
        return self.vec.fit_transform(texts).toarray().astype('float32')

    def encode(self, texts):
        if self.backend == 'bge':
            emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(emb, dtype='float32')
        return self.vec.transform(texts).toarray().astype('float32')


class BM25:
    def __init__(self, texts):
        import jieba
        from rank_bm25 import BM25Okapi
        self.jieba = jieba
        corpus = [list(jieba.cut(t)) for t in texts]
        self.bm25 = BM25Okapi(corpus)

    def scores(self, query):
        return np.asarray(self.bm25.get_scores(list(self.jieba.cut(query))), dtype='float32')


def normalize(x):
    x = np.asarray(x, dtype='float32')
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


class Index:
    def __init__(self, chunks, encoder, bm25, vectors):
        self.chunks, self.encoder, self.bm25, self.vectors = chunks, encoder, bm25, vectors

    @classmethod
    def build(cls):
        chunks = []
        for d in load_docs():
            chunks.extend(chunk_doc(d))
        enc = DenseEncoder()
        vectors = enc.fit([c['text'] for c in chunks])
        return cls(chunks, enc, BM25([c['text'] for c in chunks]), vectors)

    def search(self, query, top_k=5, alpha=0.65, title_boost=0.15):
        import jieba
        expanded = query + ' ' + ' '.join(SYNONYMS[t] for t in SYNONYMS if t in query)
        qv = self.encoder.encode([expanded])[0]
        raw = self.vectors @ qv                      # 原始余弦，保留绝对值用于拒答判定
        dense = normalize(raw)
        sparse = normalize(self.bm25.scores(expanded))
        score = alpha * dense + (1 - alpha) * sparse
        if title_boost:
            kws = [w for w in jieba.cut(query) if len(w) > 1]
            for i, c in enumerate(self.chunks):
                head = c['doc'] + c['section']
                hit = sum(1 for k in kws if k in head)
                if hit:
                    score[i] += title_boost * hit
        order = np.argsort(-score)[:top_k]
        return [{**self.chunks[i], 'score': float(score[i]), 'abs': float(raw[i]), 'id': int(i)} for i in order]


PROMPT = '''你是宠物用品店的客服助理。只能依据下面的资料回答，资料没有就说"资料里没有相关内容，建议转人工"。
回答控制在三句以内，句末用【资料x】标注引用来源。

资料：
{context}

问题：{question}
'''


def build_context(hits):
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f'[资料{i}] 来源《{h["doc"]} · {h["section"]}》\n{h["text"]}')
    return '\n\n'.join(lines)


def answer_with_llm(question, hits, api_key=None, model='deepseek-chat'):
    """接 DeepSeek；没有 key 时抛异常，由调用方回退抽取式。"""
    from openai import OpenAI
    key = api_key or os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        raise RuntimeError('no api key')
    client = OpenAI(api_key=key, base_url='https://api.deepseek.com')
    resp = client.chat.completions.create(
        model=model,
        messages=[{'role': 'user', 'content': PROMPT.format(context=build_context(hits), question=question)}],
        temperature=0.2, max_tokens=400, timeout=30,
    )
    return resp.choices[0].message.content.strip()


def answer_extractive(question, hits):
    """无 key 时的兜底：从检索结果里抽最相关的句子，附带出处。"""
    import jieba
    kws = [w for w in jieba.cut(question) if len(w) > 1]
    picked = []
    for h in hits[:2]:
        sents = split_sentences(h['text'])
        sents.sort(key=lambda s: -sum(s.count(k) for k in kws))
        for s in sents[:2]:
            if s and s not in picked:
                picked.append(f'{s}（来源《{h["doc"]} · {h["section"]}》）')
    return ' '.join(picked) if picked else '资料里没有相关内容，建议转人工。'


def answer(question, hits, api_key=None):
    try:
        return answer_with_llm(question, hits, api_key), 'deepseek'
    except Exception:
        return answer_extractive(question, hits), 'extractive'


def save_index(index):
    os.makedirs(INDEX_DIR, exist_ok=True)
    np.save(os.path.join(INDEX_DIR, 'vectors.npy'), index.vectors)
    json.dump(index.chunks, open(os.path.join(INDEX_DIR, 'chunks.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump({'backend': index.encoder.backend, 'num_chunks': len(index.chunks)}, open(os.path.join(INDEX_DIR, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
