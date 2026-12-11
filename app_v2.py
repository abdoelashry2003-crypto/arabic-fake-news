import re
import torch
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MP = "abdullahh2026/arabert-fake-news"

@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForSequenceClassification.from_pretrained(MP)
    model.eval()
    return tok, model

def clean(t):
    t = re.sub(r'[\u064B-\u0652\u0640]', '', str(t))
    t = re.sub(r'[إأآ]', 'ا', t)
    t = re.sub(r'http\S+', ' ', t)
    t = re.sub(r'[^\u0600-\u06FF\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def style_indicators(t):
    sensational = ["عاجل", "صادم", "كارثة", "فضيحة", "خطير", "مفاجأة"]
    return {
        "عدد الكلمات": len(t.split()),
        "علامات التعجب": t.count("!"),
        "علامات الاستفهام": t.count("?") + t.count("؟"),
        "أرقام": len(re.findall(r"[0-9٠-٩]+", t)),
        "كلمات إثارة": sum(t.count(w) for w in sensational),
    }

st.set_page_config(page_title="كاشف الأخبار العربية", page_icon="📰")
st.title("📰 كاشف الأخبار العربية")
st.write("الصق نص الخبر، وهيقولك هل أسلوبه أقرب لمصدر موثوق ولا غير موثوق.")

text = st.text_area("نص الخبر", height=220)

if st.button("تحقق"):
    c = clean(text)
    if len(c) < 30:
        st.warning("النص قصير جدًا، الصق خبر كامل.")
    else:
        tok, model = load()
        enc = tok(c, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=1)[0]
        p_ok = float(probs[1])

if p_ok >= 0.5:
    confidence = p_ok * 100
    st.success(f"✅ أسلوبه أقرب لمصادر موثوقة، بنسبة ثقة {confidence:.1f}%")
    st.progress(p_ok)
    st.caption(f"نسبة الثقة: {confidence:.1f}%")

else:
    confidence = (1 - p_ok) * 100
    st.error(f"⚠️ أسلوبه أقرب لمصادر غير موثوقة، بنسبة ثقة {confidence:.1f}%")
    st.progress(p_ok)
    st.caption(f"نسبة الثقة المقابلة: {100 - confidence:.1f}%")

        st.subheader("مؤشرات الأسلوب")
        ind = style_indicators(text)
        st.table(pd.DataFrame(ind.items(), columns=["المؤشر", "القيمة"]))
        st.caption("هذه المؤشرات توضيحية فقط، ولا تفسّر قرار الموديل بدقة.")

        st.caption("النتيجة تقدير آلي مبني على أسلوب كتابة الخبر، وليست حكمًا نهائيًا. تحقق دائمًا من المصدر.")
