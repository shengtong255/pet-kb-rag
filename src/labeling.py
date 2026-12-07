"""标注与数据集划分：把三类原始素材整理成意图标注集，按 7:2:1 分层抽样。

来源：
1) 知识库里的疑问式二级标题（FAQ 本身就是用户问法）
2) eval/questions.jsonl 的 20 条人工评测问句
3) 商品评论 —— 评论是陈述句，先人工改写成用户口吻的问句，再进标注集

输出：data/labeled/*.csv（Excel 可直接打开）+ label_spec.md（标注规范）
"""
import csv, json, os, random, re, glob
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB = os.path.join(ROOT, 'data', 'kb')
RAW = os.path.join(ROOT, 'data', 'raw', 'products.jsonl')
OUT = os.path.join(ROOT, 'data', 'labeled')

# 意图体系：7 类 + 兜底，按优先级从上到下匹配（先判更具体的诉求）
RULES = [
    ('退换售后', ['退', '换货', '怎么换', '买错', '售后', '退款', '质量问题', '投诉', '保修', '不合适', '开线', '破损', '坏了']),
    ('物流发货', ['发货', '物流', '快递', '几天到', '顺丰', '包邮', '运费', '签收', '时效', '什么时候到']),
    ('洗涤保养', ['洗', '晾', '掉色', '保养', '机洗', '手洗', '缩水', '缩', '味道', '异味', '静电', '掉毛']),
    ('量体方法', ['怎么量', '量尺寸', '测量', '量体', '软尺', '从哪量', '站着', '趴着', '哪个位置', '哪里量']),
    ('尺码选码', ['尺码', '多大码', '什么码', '几码', '胸围', '背长', '斤', '体重', '偏大', '偏小', '勒', '大一码', '买大', '买小']),
    ('材质安全', ['材质', '面料', '成分', '安全', '误食', '过敏', '甲醛', '透气', '闷', '纽扣', '配件', '摇粒绒']),
    ('版型款式', ['版型', '款式', '四脚', '背心', '帽子', '颜色', '好看', '搭配', '穿脱', '领口', '尾巴', '猫能', '猫可以', '短腿']),
]
LABELS = [r[0] for r in RULES] + ['其他']

# 评论 -> 用户问句的人工改写（保持原意，只改口吻）
REVIEW_AS_Q = {
    '柯基妈妈 —— 10 斤柯基穿 M 正好，胸围 42。': ('10 斤柯基胸围 42 穿 M 码合适吗？', '尺码选码'),
    '豆豆 —— 尺码偏小，我家泰迪 7 斤穿 S 有点勒，建议往大一码。': ('泰迪 7 斤穿 S 码会不会勒？', '尺码选码'),
    '阿黄 —— 洗了两次没有掉色，防水也不错。': ('这件衣服洗几次会掉色吗？', '洗涤保养'),
    '小满 —— 拉链头有点砰脖子，退了换的。': ('拉链头砰脖子能退换吗？', '退换售后'),
    '奶茶 —— 背长 30 的比熊穿 M 刚好，帽檐不挡眼睛。': ('比熊背长 30 选 M 码可以吗？', '尺码选码'),
    '老周 —— 猫也能穿，就是尾巴口有点大。': ('猫穿这款尾巴位置会不会太大？', '版型款式'),
    'lily —— 收到有味道，晾了两天才散。': ('衣服收到有味道正常吗？', '洗涤保养'),
    '三花 —— 反光条晚上遛狗很有用。': ('这款雨衣晚上遛狗有反光条吗？', '版型款式'),
    '布丁 —— 8 斤泰迪穿 S 正好，弹力很大。': ('8 斤泰迪穿 S 码弹力够吗？', '尺码选码'),
    '大橘 —— 洗后缩了一点，建议买大一码。': ('毛衣洗完会缩水吗？', '洗涤保养'),
    '米粒 —— 领口松，跑两步就歪了。': ('领口松，跑起来会歪吗？', '版型款式'),
    '阿福 —— 同款买了三件，性价比高。': ('这款毛衣值得回购吗？', '其他'),
}

INTERROG = ('？', '吗', '怎么', '为什么', '哪些', '多少', '如何', '能不能', '要不要', '几')


def rule_label(text):
    for label, kws in RULES:
        if any(k in text for k in kws):
            return label
    return '其他'


def load_seeds():
    rows = []
    for path in sorted(glob.glob(os.path.join(KB, '*.md'))):
        name = os.path.basename(path)[:-3].split('-', 1)[1]
        for line in open(path, encoding='utf-8'):
            if not line.startswith('## '):
                continue
            q = line[3:].strip()
            if not any(t in q for t in INTERROG):
                continue                      # 非疑问式标题不是用户问法，丢弃
            rows.append({'text': q, 'label': rule_label(q), 'source': 'kb_heading', 'doc': name})

    for line in open(os.path.join(ROOT, 'eval', 'questions.jsonl'), encoding='utf-8'):
        if line.strip():
            it = json.loads(line)
            rows.append({'text': it['q'], 'label': rule_label(it['q']), 'source': 'eval_set', 'doc': it['doc']})

    if os.path.exists(RAW):
        norm = {re.sub(r'\s+', '', k): v for k, v in REVIEW_AS_Q.items()}
        for line in open(RAW, encoding='utf-8'):
            it = json.loads(line)
            for rv in it['reviews']:
                key = re.sub(r'\s+', '', rv.lstrip('买家：').strip())
                if key in norm:
                    q, lab = norm[key]
                    rows.append({'text': q, 'label': lab, 'source': 'review_rewrite', 'doc': it['title'][:12]})
                else:
                    print('[warn] 评论未匹配改写表:', rv[:30])
    return rows


def clean(rows):
    seen, out = set(), []
    for r in rows:
        t = re.sub(r'\s+', '', r['text'])
        if len(t) < 4 or t in seen:
            continue
        seen.add(t)
        r['text'] = r['text'].strip()
        out.append(r)
    return out


def split(rows, seed=42):
    rnd = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(r['label'], []).append(r)
    train, val, test = [], [], []
    for label, items in sorted(by.items()):
        rnd.shuffle(items)
        n = len(items)
        n_test = max(1, round(n * 0.1)) if n >= 6 else 0
        n_val = max(1, round(n * 0.2)) if n >= 6 else 1
        test += items[:n_test]
        val += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]
    # 测试集太小指标会抖，从最大类里再挑几条过去补齐到 6 条
    while len(test) < 6 and len(train) > len(by):
        biggest = max(by, key=lambda k: sum(1 for r in train if r['label'] == k))
        cand = [r for r in train if r['label'] == biggest]
        if len(cand) <= 3:
            break
        pick = cand[0]
        train.remove(pick)
        test.append(pick)
    return train, val, test


def dump(path, rows):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:   # utf-8-sig：Excel 打开不乱码
        w = csv.DictWriter(f, fieldnames=['id', 'text', 'label', 'source', 'doc'])
        w.writeheader()
        for i, r in enumerate(rows, 1):
            w.writerow({'id': f'S{i:04d}', 'text': r['text'], 'label': r['label'],
                        'source': r['source'], 'doc': r['doc']})


SPEC = '''# 意图标注规范（v1）

## 标签体系（7 类 + 兜底）

| 标签 | 判定要点 | 典型问句 |
|---|---|---|
| 尺码选码 | 问穿多大、码数，或胸围/背长/体重与码的对应 | “8 斤泰迪穿什么码” |
| 量体方法 | 问怎么量、量哪里、用什么工具 | “胸围从哪个位置量” |
| 材质安全 | 问面料、成分、是否安全、会不会过敏误食 | “这个面料闷不闷” |
| 洗涤保养 | 问怎么洗、能不能机洗、掉色缩水异味 | “洗完会缩水吗” |
| 退换售后 | 问能不能退、换货、质量问题怎么处理 | “穿着勒能换吗” |
| 物流发货 | 问多久发、什么快递、包不包邮 | “今天下单什么时候到” |
| 版型款式 | 问版型、款式、四脚/背心、颜色、穿脱便利 | “四脚衣和背心哪个好” |
| 其他 | 以上都不属于，或一句话含多个意图且无法拆分 | “你们店在哪” |

## 三条判定规则

1. **一句话只打一个主标签**：按用户真正想解决的问题判，不按出现的词判。例：“8 斤穿 M 会不会小，洗了缩水吗”有两个意图，取先问的那个，另一个另起一条。
2. **词表冲突时按优先级**：退换售后 > 物流发货 > 洗涤保养 > 尺码选码 > 量体方法 > 材质安全 > 版型款式。因为“洗了掉色能退吗”用户真实诉求是退。
3. **评论不能直接当问句**：评论是陈述句（“洗了两次没掉色”），必须先改写成用户口吻（“洗几次会掉色吗”）再标注；纯好评无信息量的丢弃。

## 划分

分层抽样 7:2:1（按标签分层，固定随机种子 42）；样本数不足 6 的类只进验证集，不进测试集，避免测试集里只有一条导致指标跳动。
'''


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = clean(load_seeds())
    train, val, test = split(rows)
    dump(os.path.join(OUT, 'labeled_all.csv'), rows)
    dump(os.path.join(OUT, 'train.csv'), train)
    dump(os.path.join(OUT, 'val.csv'), val)
    dump(os.path.join(OUT, 'test.csv'), test)
    open(os.path.join(OUT, 'label_spec.md'), 'w', encoding='utf-8').write(SPEC)
    dist = Counter(r['label'] for r in rows)
    print(f'样本 {len(rows)} 条 | train {len(train)} / val {len(val)} / test {len(test)}')
    for k, v in dist.most_common():
        print(f'  {k}: {v}')
    print('来源分布:', dict(Counter(r['source'] for r in rows)))


if __name__ == '__main__':
    main()
