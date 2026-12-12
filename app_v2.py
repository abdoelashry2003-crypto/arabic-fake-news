import re
import torch
import pandas as pd
import streamlit as st
from datetime import datetime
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

col1, col2 = st.columns(2)

with col1:
    if st.button("📰 خبر رسمي"):
        st.session_state["news_text"] = (
            "أعلنت وزارة التعليم عن بدء التسجيل في البرامج التدريبية الجديدة "
            "لطلاب الجامعات، وذلك في إطار خطة تطوير المهارات الرقمية. "
            "وأوضحت الوزارة أن تفاصيل التسجيل والشروط متاحة عبر موقعها الرسمي."
        )

with col2:
    if st.button("🚨 خبر مثير"):
        st.session_state["news_text"] = (
            "عاجل وصادم! مفاجأة غير متوقعة تثير الجدل على مواقع التواصل، "
            "وتفاصيل خطيرة يتداولها المستخدمون وسط حالة من الدهشة والتساؤلات. "
            "تابعوا التفاصيل لمعرفة ما حدث."
        )
if "history" not in st.session_state:
    st.session_state["history"] = []
text = st.text_area("نص الخبر", height=220, key="news_text")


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
            st.success(f"✅ \u2066{confidence:.1f}%\u2069 : أسلوب المصدر أقرب إلى مصادر موثوقة بنسبة")
        else:
            confidence = (1 - p_ok) * 100
            st.error(f"⚠️ \u2066{confidence:.1f}%\u2069 : أسلوب المصدر أقرب إلى مصادر غير موثوقة بنسبة")

        result = "موثوق" if p_ok >= 0.5 else "غير موثوق"

        st.session_state["history"].append({
            "التاريخ والوقت": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "نص الخبر": text,
            "التصنيف": result,
            "النسبة": f"{confidence:.1f}%"
        })

        st.progress(p_ok)
        st.caption(f"\u2066{p_ok*100:.1f}%\u2069 : احتمالية أن يكون المصدر أقرب لمصادر موثوقة")

        st.subheader("مؤشرات الأسلوب")

        ind = style_indicators(text)
        st.table(pd.DataFrame(ind.items(), columns=["المؤشر", "القيمة"]))
        st.caption("النتيجة تقدير آلي مبني على أسلوب كتابة الخبر، وليست حكمًا نهائيًا. تحقق دائمًا من المصدر.")


st.divider()
with st.expander("عن المشروع وحدوده"):
    st.markdown("""
**ماذا يفعل النظام؟** يقدّر هل أسلوب كتابة الخبر أقرب لمصادر موثوقة أو غير موثوقة.

**ما الذي لا يفعله؟** لا يحكم على صحة الخبر نفسه، لأن بيانات التدريب (AFND) مصنّفة على مستوى الموقع كله وليس الخبر الواحد.
""")
    results = pd.DataFrame(
        [
            ["عشوائي (فيه تسريب)", "AraBERT", "\u206684.0%\u2069"],
            ["بحسب الموقع (مواقع جديدة)", "AraBERT", "\u206658.6%\u2069"],
            ["بحسب الموقع (مواقع جديدة)", "TF-IDF + LogReg", "\u206663.3%\u2069"],
        ],
        columns=["التقسيم", "الموديل", "الدقة"],
    )
    st.table(results)
    st.caption("التقسيم بحسب الموقع هو الأقرب لأداء النظام على مصادر جديدة.")
    st.divider()
st.subheader("📋 سجل عمليات الفحص")

if st.session_state["history"]:
    history_df = pd.DataFrame(st.session_state["history"])

    st.dataframe(history_df, use_container_width=True)

    csv = history_df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="📥 تحميل سجل الفحص CSV",
        data=csv,
        file_name="news_check_history.csv",
        mime="text/csv"
    )
else:
    st.info("لا توجد عمليات فحص حتى الآن.")
