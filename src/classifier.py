"""意图分类基线：字符 n-gram + 最近质心 / KNN 两套，先跑通再谈换模型。

小样本场景不直接上 BERT：26 条训练样本，基线先立住，再谈微调收益。
"""
import csv, os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors import NearestCentroid
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, 'data', 'labeled')


def load(name):
    rows = list(csv.DictReader(open(os.path.join(LAB, name), encoding='utf-8-sig')))
    return [r['text'] for r in rows], [r['label'] for r in rows]


def main():
    xtr, ytr = load('train.csv')
    xva, yva = load('val.csv')
    xte, yte = load('test.csv')
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), min_df=1)
    Xtr = vec.fit_transform(xtr)
    Xva, Xte = vec.transform(xva), vec.transform(xte)

    models = {
        'KNN(k=3)': KNeighborsClassifier(n_neighbors=min(3, len(xtr)), metric='cosine'),
        '最近质心': NearestCentroid(),
    }
    report = []
    for name, m in models.items():
        m.fit(Xtr, ytr)
        va = (m.predict(Xva) == np.array(yva)).mean()
        te = (m.predict(Xte) == np.array(yte)).mean()
        print(f'{name:10s} val acc={va:.3f}  test acc={te:.3f}')
        report.append((name, va, te))

    best = max(report, key=lambda x: x[1])
    print('baseline 建议:', best[0])
    with open(os.path.join(ROOT, 'reports', 'intent_baseline.md'), 'w', encoding='utf-8') as f:
        f.write('# 意图分类基线\n\n')
        f.write(f'训练 {len(xtr)} / 验证 {len(yva)} / 测试 {len(yte)}，8 类意图，字符 1-3gram + TF-IDF。\n\n')
        f.write('| 模型 | 验证准确率 | 测试准确率 |\n|---|---|---|\n')
        for n, va, te in report:
            f.write(f'| {n} | {va:.3f} | {te:.3f} |\n')
        f.write('\n结论：样本量太小（26 条训练），准确率波动大，只作为“管线跑通”的证据，'
                '不作为模型效果结论；真实场景需扩到每类 200 条以上再谈微调 BERT。\n')


if __name__ == '__main__':
    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    main()
