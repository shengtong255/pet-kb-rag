"""幻觉与拒答控制：答案句级引用支持率 + 检索分数阈值的拒答判定。"""
import re

SUPPORT_TAU = 0.22      # 句子与所引资料的字符三元组重合度阈值
REFUSE_TAU = 0.58       # 原始余弦阈值，扫参得到：误拒 0%、域外拦截 100%


def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[。！？；\n])', text) if s.strip()]


def _jaccard(a, b, n=3):
    A = {a[i:i + n] for i in range(max(0, len(a) - n + 1))}
    B = {b[i:i + n] for i in range(max(0, len(b) - n + 1))}
    return len(A & B) / max(1, len(A | B))


def support_check(answer, hits, tau=SUPPORT_TAU):
    """逐句算与所引资料的句级重合：太低说明这句是模型自己编的。"""
    pool = []
    for h in hits:
        pool.extend(sentences(h['text']))
    detail, supported = [], 0
    for s in sentences(answer):
        best = max((_jaccard(s, p) for p in pool), default=0.0)
        ok = best >= tau
        supported += ok
        detail.append({'sentence': s[:60], 'support': round(best, 2), 'ok': ok})
    total = max(1, len(detail))
    return {'support_rate': round(supported / total, 3), 'sentences': detail}


def should_refuse(hits, tau=REFUSE_TAU):
    """只有一条命中也勉强，分数低就别硬答——宁可转人工，不可编。

    注意：一定要用原始余弦分（abs），不能用 min-max 归一化后的 score，
    归一化是在候选集内做的，top1 永远接近 1，做阈值毫无意义。
    """
    if not hits:
        return True, 0.0
    top = max(h.get('abs', h['score']) for h in hits)
    return top < tau, round(top, 3)


REFUSAL = '资料里没有相关内容，建议转人工核实。'
