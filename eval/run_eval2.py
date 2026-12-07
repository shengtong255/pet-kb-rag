"""全链路评测：检索（粗排 vs 重排）、拒答、引用支持率。

跑三组对照：
  A 向量检索（bge）top_k=4
  B 向量 + BM25 混合（alpha=0.7）
  C 混合 + 重排序
"""
import json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from rag_core import Index, answer, save_index  # noqa: E402
from rerank import rerank  # noqa: E402
from guard import support_check, should_refuse, REFUSAL  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QS = [json.loads(l) for l in open(os.path.join(ROOT, 'eval', 'questions.jsonl'), encoding='utf-8') if l.strip()]
OOS = [json.loads(l) for l in open(os.path.join(ROOT, 'eval', 'oos.jsonl'), encoding='utf-8') if l.strip()]


def hit_rate(hits, doc, k):
    return doc in [h['doc'] for h in hits[:k]]


def evaluate(index, mode):
    rows, lat, sup = [], [], []
    h1 = h3 = 0
    for item in QS:
        t = time.time()
        if mode == 'dense':
            hits = index.search(item['q'], top_k=4, alpha=1.0, title_boost=0)
        elif mode == 'hybrid':
            hits = index.search(item['q'], top_k=4, alpha=0.7)
        else:
            raw = index.search(item['q'], top_k=4, alpha=0.7)
            wide = index.search(item['q'], top_k=12, alpha=0.7)
            hits = rerank(item['q'], wide, top_k=4)
        lat.append((time.time() - t) * 1000)
        ans, _ = answer(item['q'], hits)
        sup.append(support_check(ans, hits)['support_rate'])
        ok1, ok3 = hit_rate(hits, item['doc'], 1), hit_rate(hits, item['doc'], 3)
        h1 += ok1
        h3 += ok3
        rows.append({'q': item['q'], 'hit@1': ok1, 'hit@3': ok3,
                     'top1': f"{hits[0]['doc']}·{hits[0]['section']}"})
    n = len(QS)
    return {'mode': mode, 'hit@1': round(h1 / n, 3), 'hit@3': round(h3 / n, 3),
            'support_rate': round(sum(sup) / n, 3), 'avg_ms': round(sum(lat) / n, 1)}, rows


def refusal_eval(index, tau):
    """在域内 20 条上不该拒，域外 6 条上该拒。"""
    miss = sum(1 for it in QS if should_refuse(rerank(it['q'], index.search(it['q'], top_k=12, alpha=0.7)), tau)[0])
    catch = sum(1 for it in OOS if should_refuse(rerank(it['q'], index.search(it['q'], top_k=12, alpha=0.7)), tau)[0])
    return {'tau': tau, 'false_refuse': round(miss / len(QS), 3),
            'oos_caught': round(catch / len(OOS), 3)}


def main():
    t0 = time.time()
    index = Index.build()
    print('backend =', index.encoder.backend, '| chunks =', len(index.chunks))
    results = {}
    for mode in ('dense', 'hybrid', 'hybrid+rerank'):
        m, rows = evaluate(index, mode)
        results[mode] = m
        print(mode, m)

    # 阈值扫描：找一个既少误拒、又能挡住域外问题的分数线
    sweep = [refusal_eval(index, t) for t in (0.40, 0.45, 0.50, 0.55, 0.58, 0.60, 0.62, 0.65)]
    for s in sweep:
        print('tau=%.2f 误拒=%.2f 域外拦截=%.2f' % (s['tau'], s['false_refuse'], s['oos_caught']))
    best = min(sweep, key=lambda s: (s['false_refuse'] + (1 - s['oos_caught'])))

    save_index(index)
    rep = {'config': {'backend': index.encoder.backend, 'num_chunks': len(index.chunks),
                      'num_docs': len(set(c['doc'] for c in index.chunks)),
                      'top_k': 4, 'alpha': 0.7, 'chunk': '380 字 / 重叠 80'},
           'retrieval': results, 'refusal_sweep': sweep,
           'refusal_best': best, 'elapsed_s': round(time.time() - t0, 1)}
    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    json.dump(rep, open(os.path.join(ROOT, 'reports', 'eval_report_v2.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('best refusal:', best)


if __name__ == '__main__':
    main()
