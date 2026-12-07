"""工具层（MCP 风格）：把知识库、尺码表、订单查询封装成可被模型调用的工具。

没有 API Key 时用规则版 planner 代替模型的 function calling，
工具 schema、参数校验、执行与结果回填的链路与接大模型时完全一致。
"""
import json, re, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_core import Index, answer  # noqa: E402
from rerank import rerank  # noqa: E402
from guard import should_refuse, REFUSAL  # noqa: E402

TOOLS = [
    {
        'name': 'search_kb',
        'description': '在宠物用品知识库里检索，返回命中的资料片段与出处',
        'inputSchema': {
            'type': 'object',
            'properties': {'query': {'type': 'string'}, 'top_k': {'type': 'integer', 'default': 4}},
            'required': ['query'],
        },
    },
    {
        'name': 'get_size_chart',
        'description': '按体重区间查尺码建议，返回推荐码与胸围范围',
        'inputSchema': {
            'type': 'object',
            'properties': {'weight_jin': {'type': 'number'}},
            'required': ['weight_jin'],
        },
    },
    {
        'name': 'get_order_status',
        'description': '按订单号查物流与发货状态',
        'inputSchema': {
            'type': 'object',
            'properties': {'order_id': {'type': 'string'}},
            'required': ['order_id'],
        },
    },
    {
        'name': 'escalate_human',
        'description': '知识库无法回答或涉及售后纠纷时，转人工客服',
        'inputSchema': {
            'type': 'object',
            'properties': {'reason': {'type': 'string'}},
            'required': ['reason'],
        },
    },
]

# 演示用的尺码表（与知识库 01 篇口径一致）
SIZE = [(0, 5, 'XS', '28-32'), (5, 8, 'S', '32-36'), (8, 12, 'M', '36-42'),
        (12, 18, 'L', '42-48'), (18, 99, 'XL', '48-56')]
ORDERS = {'20261206001': {'status': '已发货', 'carrier': '中通', 'eta': '明天 18 点前'}}


def search_kb(query, top_k=4, index=None):
    index = index or Index.build()
    hits = rerank(query, index.search(query, top_k=top_k * 3, alpha=0.7), top_k=top_k)
    return {'hits': hits, 'brief': [f"{h['doc']}·{h['section']}" for h in hits]}


def get_size_chart(weight_jin):
    for lo, hi, code, girth in SIZE:
        if lo <= weight_jin < hi:
            return {'code': code, 'girth_cm': girth, 'note': '体重只是初筛，最终按胸围定码'}
    return {'code': None, 'note': '体重超出常规区间，建议实测胸围'}


def get_order_status(order_id):
    return ORDERS.get(order_id, {'status': '查不到该订单，请核对单号或转人工'})


def escalate_human(reason):
    return {'ticket': 'H-0001', 'reason': reason, 'sla': '工作时间 10 分钟内响应'}


EXEC = {'search_kb': search_kb, 'get_size_chart': get_size_chart,
        'get_order_status': get_order_status, 'escalate_human': escalate_human}


def plan(query):
    """规则版意图路由，等价于模型选工具那一步。"""
    m = re.search(r'(\d{8,})', query)
    if m:
        return [('get_order_status', {'order_id': m.group(1)})]
    w = re.search(r'(\d+(?:\.\d+)?)\s*(斤|kg|公斤)', query)
    if w and re.search(r'码|穿|size', query, re.I):
        jin = float(w.group(1)) * (2 if w.group(2) != '斤' else 1)
        return [('get_size_chart', {'weight_jin': jin}), ('search_kb', {'query': query})]
    if re.search(r'退|换|投诉|赔偿|发票', query):
        return [('search_kb', {'query': query}), ('escalate_human', {'reason': '售后类问题需人工确认'})]
    return [('search_kb', {'query': query})]


def run(query, index=None, max_steps=3):
    trace, hits, facts = [], [], []
    for name, args in plan(query)[:max_steps]:
        try:
            schema = next(t for t in TOOLS if t['name'] == name)['inputSchema']
            for req in schema.get('required', []):
                if req not in args:
                    raise ValueError(f'缺少必填参数 {req}')
            result = EXEC[name](index=index, **args) if name == 'search_kb' else EXEC[name](**args)
        except Exception as exc:
            result = {'error': f'{type(exc).__name__}: {exc}'}
        trace.append({'tool': name, 'args': args, 'result': {k: v for k, v in result.items() if k != 'hits'}})
        if result.get('hits'):
            hits = result['hits']
        elif name == 'get_order_status' and 'status' in result:
            facts.append(f"订单 {args['order_id']}：{result['status']}，{result.get('carrier', '')}，预计 {result.get('eta', '')}。")
        elif name == 'get_size_chart' and result.get('code'):
            facts.append(f"按体重初筛建议 {result['code']} 码（胸围 {result['girth_cm']} cm），{result['note']}。")

    refuse, top = should_refuse(hits)
    if hits and refuse:
        text = '；'.join(facts) + (' ' if facts else '') + REFUSAL
        trace.append({'tool': 'refuse_guard', 'args': {'top_score': top}, 'result': {'refused': True}})
    elif facts:
        tail = answer(query, hits)[0] if hits else ''
        text = ' '.join(facts) + (' ' + tail if tail and not tail.startswith('资料里') else '')
    elif hits:
        text = answer(query, hits)[0]
    else:
        text = REFUSAL
    return {'query': query, 'trace': trace, 'answer': text}


if __name__ == '__main__':
    for q in ['我家狗 9 斤，穿什么码？', '订单 20261206001 到哪了？',
              '洗了掉色能退吗？', '你们公司有实体店吗？']:
        r = run(q, index=Index.build())
        print('问:', q)
        for t in r['trace']:
            print('  调用:', t['tool'], t['args'], '->', json.dumps(t['result'], ensure_ascii=False)[:90])
        print('  答:', r['answer'][:90])
