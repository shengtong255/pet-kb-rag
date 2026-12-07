"""商品页抓取（演示版）：requests 优先，失败回退本地快照；输出结构化 jsonl。

真实场景里换成电商站点实际 URL + 合规频率控制即可，解析逻辑不变。
"""
import json, os, time, re
from bs4 import BeautifulSoup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(RAW, 'products.jsonl')
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36'

URLS = [
    'https://example-shop.local/item/1001',
    'https://example-shop.local/item/1002',
    'https://example-shop.local/item/1003',
]


def fetch(url, timeout=6):
    """先走网络，失败回退本地快照（离线可复现）。"""
    try:
        import requests
        r = requests.get(url, headers={'User-Agent': UA}, timeout=timeout)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or 'utf-8'
        return r.text, 'http'
    except Exception as exc:
        sku = re.findall(r'(\d{4})', url)[-1]
        path = os.path.join(RAW, f'sku_{sku}.html')
        print(f'[fallback] {url} -> {os.path.basename(path)} ({type(exc).__name__})')
        return open(path, encoding='utf-8').read(), 'snapshot'


def parse(html, url):
    soup = BeautifulSoup(html, 'html.parser')
    box = soup.select_one('.sku') or soup
    title = (box.select_one('h1.title') or box).get_text(strip=True)
    price_el = box.select_one('.price')
    price = float(re.sub(r'[^\d.]', '', price_el.get_text())) if price_el else None
    attrs = {}
    for li in box.select('.attrs li'):
        txt = li.get_text(' ', strip=True)
        if '：' in txt:
            k, v = txt.split('：', 1)
            attrs[k.strip()] = v.strip()
    reviews = [p.get_text(' ', strip=True) for p in box.select('.reviews p')]
    return {
        'url': url,
        'sku': url.rsplit('/', 1)[-1],
        'title': title,
        'price': price,
        'attrs': attrs,
        'reviews': reviews,
        'review_count': len(reviews),
    }


def main():
    os.makedirs(RAW, exist_ok=True)
    rows, seen = [], set()
    for url in URLS:
        html, src = fetch(url)
        row = parse(html, url)
        row['source'] = src
        if row['sku'] in seen:          # 去重
            continue
        seen.add(row['sku'])
        rows.append(row)
        time.sleep(0.3)                  # 频率控制，别把对方站点打挂
    with open(OUT, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    total_reviews = sum(r['review_count'] for r in rows)
    print(f'抓取 {len(rows)} 个商品页，评论 {total_reviews} 条 -> {OUT}')
    for r in rows:
        print(' -', r['sku'], r['title'][:24], r['price'], r['source'])


if __name__ == '__main__':
    main()
