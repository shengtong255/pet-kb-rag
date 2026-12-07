"""生成式评测（需要 LLM Key）：要点覆盖率、幻觉率、引用支持率。

没有 Key 时脚本会打印提示并退出，不影响其他评测。
用法：
    export DEEPSEEK_API_KEY=sk-xxx
    python eval/run_gen_eval.py
输出：reports/gen_eval.json
"""
import json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from rag_core import Index, answer_with_llm, answer_extractive  # noqa: E402
from rerank import rerank  # noqa: E402
from guard import support_check, should_refuse  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QS = [json.loads(l) for l in open(os.path.join(ROOT, 'eval', 'questions.jsonl'), encoding='utf-8') if l.strip()]
OOS = [json.loads(l) for l in open(os.path.join(ROOT, 'eval', 'oos.jsonl'), encoding='utf-8') if l.strip()]


def cite_ok(ans, hits):
    """答案里标注的来源编号，是否落在检索前 3 名。"""
    idxs = [int(i) for i in re.findall(r'资料\s*(\d)', ans)]
    return bool(idxs) and all(1 <= i <= min(3, len(hits)) for i in idxs)


def main():
    if not os.environ.get('DEEPSEEK_API_KEY'):
        print('未检测到 DEEPSEEK_API_KEY，跳过生成式评测；先 export 再运行。')
        return
    index = Index.build()
    rows, kw_sum, sup_sum, cite_sum, refuse_ok = [], 0.0, 0.0, 0, 0
    for item in QS:
        hits = rerank(item['q'], index.search(item['q'], top_k=12, alpha=0.7), top_k=4)
        refuse, top = should_refuse(hits)
        if refuse:
            ans, provider = '资料里没有相关内容，建议转人工核实。', 'guard'
        else:
            try:
                ans, provider = answer_with_llm(item['q'], hits), 'deepseek'
            except Exception as exc:
                ans, provider = answer_extractive(item['q'], hits), f'fallback:{type(exc).__name__}'
        kw = sum(1 for k in item['kw'] if k.replace(' ', '') in ans.replace(' ', '')) / len(item['kw'])
        sup = support_check(ans, hits)['support_rate'] if provider == 'deepseek' else None
        ok = cite_ok(ans, hits)
        kw_sum += kw
        sup_sum += sup or 0
        cite_sum += ok
        rows.append({'q': item['q'], 'provider': provider, 'keyword_coverage': round(kw, 2),
                     'support_rate': sup, 'cite_ok': ok, 'answer': ans[:200]})
        print(f'{"OK " if ok else "CITE"} kw={kw:.2f} sup={sup} | {item["q"]}')

    for item in OOS:
        hits = rerank(item['q'], index.search(item['q'], top_k=12, alpha=0.7), top_k=4)
        refuse, _ = should_refuse(hits)
        refuse_ok += refuse
        rows.append({'q': item['q'], 'type': 'out_of_scope', 'refused': refuse})

    n = len(QS)
    rep = {
        'model': os.environ.get('GEN_MODEL', 'deepseek-chat'),
        'n_in_scope': n, 'n_out_of_scope': len(OOS),
        'keyword_coverage': round(kw_sum / n, 3),
        'claim_support_rate': round(sup_sum / n, 3),   # 句级引用支持率，越低越像编
        'citation_accuracy': round(cite_sum / n, 3),
        'oos_refusal_rate': round(refuse_ok / len(OOS), 3),
        'cases': rows,
    }
    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    json.dump(rep, open(os.path.join(ROOT, 'reports', 'gen_eval.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != 'cases'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
