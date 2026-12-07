'''Streamlit 界面：提问 → 意图识别 → 检索/重排 → 拒答判定 → 回答 → 引用与幻觉体检。'''
import os, json, sys
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from rag_core import Index, answer
from rerank import rerank
from guard import should_refuse, support_check, REFUSAL
from tools import plan, TOOLS

st.set_page_config(page_title='宠物 AI 客服知识库（RAG + Agent）', page_icon='🐾', layout='wide')

ROOT = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource(show_spinner='正在构建索引…')
def get_index():
    return Index.build()


st.title('宠物 AI 客服知识库')
st.caption('检索增强 + 重排 + 拒答 + 工具调用：答案只依据知识库，标注出处，答不了转人工。')

with st.sidebar:
    st.subheader('检索参数')
    top_k = st.slider('top_k', 2, 6, 4)
    alpha = st.slider('向量权重 alpha', 0.0, 1.0, 0.7, 0.05)
    boost = st.slider('标题加权', 0.0, 0.5, 0.15, 0.05)
    use_rr = st.checkbox('开启重排序', value=True)
    st.divider()
    st.subheader('可用工具')
    for t in TOOLS:
        st.caption(f"· {t['name']} — {t['description']}")
    st.divider()
    st.caption('向量后端：' + get_index().encoder.backend)

q = st.text_input('问点什么', placeholder='例如：我家狗 8 斤、胸围 40，应该穿什么码？')

if q:
    idx = get_index()
    hits = idx.search(q, top_k=top_k, alpha=alpha, title_boost=boost)
    if use_rr:
        hits = rerank(q, idx.search(q, top_k=12, alpha=alpha, title_boost=boost), top_k=top_k)
    refuse, top_score = should_refuse(hits)
    ans, provider = (REFUSAL, 'refuse_guard') if refuse else answer(q, hits)
    chk = support_check(ans, hits) if not refuse else {'support_rate': 1.0, 'sentences': []}

    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.subheader('回答')
        st.write(ans)
        if refuse:
            st.warning(f'知识库没有可靠依据（最高余弦 {top_score} < 0.58），已转人工。')
        st.caption(f'生成方式：{provider}（未配置 DEEPSEEK_API_KEY 时为抽取式兜底）｜句级引用支持率 {chk["support_rate"]}')
    with col_b:
        st.subheader('引用来源')
        for i, h in enumerate(hits, 1):
            with st.container(border=True):
                st.markdown(f"**资料{i}｜{h['doc']}**")
                st.caption(f"{h['section']} · 混合分 {h['score']:.3f} · 余弦 {h.get('abs', 0):.3f}")
                with st.expander('查看原文'):
                    st.write(h['text'])

    with st.expander('工具路由与幻觉体检'):
        st.write('规则版规划结果（接模型后由 function calling 决定）：', plan(q))
        st.write('逐句支持度：', chk['sentences'])

st.divider()
tab1, tab2, tab3 = st.tabs(['评测结果', '意图标注集', '知识库文档'])
with tab1:
    path = os.path.join(ROOT, 'reports', 'eval_report_v2.json')
    if os.path.exists(path):
        rep = json.load(open(path, encoding='utf-8'))
        for mode, m in rep['retrieval'].items():
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(f'{mode} hit@1', m['hit@1'])
            c2.metric('hit@3', m['hit@3'])
            c3.metric('引用支持率', m['support_rate'])
            c4.metric('平均时延 ms', m['avg_ms'])
        st.caption(f"拒答阈值：{rep['refusal_best']}（误拒率 / 域外拦截率）")
        st.caption(f"配置：{rep['config']}")
    else:
        st.info('还没有评测报告，先运行 python eval/run_eval2.py')
with tab2:
    import csv
    rows = list(csv.DictReader(open(os.path.join(ROOT, 'data', 'labeled', 'labeled_all.csv'), encoding='utf-8-sig')))
    st.write(f'共 {len(rows)} 条标注样本')
    st.dataframe(rows, use_container_width=True)
with tab3:
    for f in sorted(os.listdir(os.path.join(ROOT, 'data', 'kb'))):
        with st.expander(f):
            st.markdown(open(os.path.join(ROOT, 'data', 'kb', f), encoding='utf-8').read())
