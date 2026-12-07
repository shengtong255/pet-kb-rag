"""重排序：粗排取 topN 候选，再用多路特征精排——召回看覆盖，排序看精细。"""
import re
import numpy as np

# 粗排多召回几条，精排只留 top_k
RERANK_DEPTH = 12


def _terms(text):
    import jieba
    return [w for w in jieba.cut(text) if len(w) > 1]


def _jaccard(a, b, n=3):
    A = {a[i:i + n] for i in range(max(0, len(a) - n + 1))}
    B = {b[i:i + n] for i in range(max(0, len(b) - n + 1))}
    return len(A & B) / max(1, len(A | B))


def _best_sentence(query, text):
    sents = [s for s in re.split(r'(?<=[。！？；\n])', text) if s.strip()]
    return max((_jaccard(query, s) for s in sents), default=0.0)


def rerank(query, hits, top_k=4, depth=RERANK_DEPTH):
    """四路特征加权：语义分、词命中覆盖、章节先验、最佳句重合。"""
    cand = hits[:depth]
    terms = _terms(query)
    out = []
    for h in cand:
        cover = sum(1 for t in terms if t in h['text']) / max(1, len(terms))
        prior = sum(1 for t in terms if t in (h['doc'] + h['section'])) / max(1, len(terms))
        sent = _best_sentence(query, h['text'])
        base = h['score']
        h = dict(h)
        h['rr_score'] = 0.45 * base + 0.25 * cover + 0.15 * prior + 0.15 * sent
        h['feat'] = {'base': round(base, 3), 'cover': round(cover, 2), 'prior': round(prior, 2), 'sent': round(sent, 2)}
        out.append(h)
    out.sort(key=lambda x: -x['rr_score'])
    return out[:top_k]
