import random
import os
import joblib
from supabase import create_client
import re
import torch
import pandas as pd
import streamlit as st
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="كاشف الأخبار العربية", page_icon="📰")

MP = "abdullahh2026/arabert-fake-news"


@st.cache_resource
def connect_db():
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)


supabase = connect_db()


formal_news = [
    "أعلنت جهة تعليمية عن فتح باب التسجيل في برامج تدريبية جديدة للطلاب.",
    "بدأت إحدى الجامعات استقبال طلبات الالتحاق بالأنشطة الطلابية للفصل الدراسي الجديد.",
    "أوضحت جهة خدمية أن إجراءات التقديم أصبحت متاحة عبر موقعها الإلكتروني.",
    "أعلنت مؤسسة تعليمية عن تنظيم ندوة للتوعية بأهمية الأمن السيبراني.",
    "بدأت إحدى المؤسسات استقبال طلبات المشاركة في مبادرة لدعم الطلاب.",
    "أفادت جهة رسمية باستمرار أعمال تطوير الخدمات المقدمة للمواطنين.",
    "أعلنت إدارة تعليمية عن جدول مواعيد الاختبارات للفصل الدراسي الحالي.",
    "نشرت مؤسسة بحثية تقريرًا يتناول تطورات استخدام التكنولوجيا في التعليم.",
    "أوضحت جهة مختصة شروط التقديم للاستفادة من برنامج تدريبي جديد.",
    "أعلنت مؤسسة عن تنظيم مؤتمر لمناقشة الابتكار والتحول الرقمي."
]

sensational_news = [
    "عاجل وصادم! تطورات مفاجئة تثير جدلًا واسعًا على مواقع التواصل.",
    "مفاجأة غير متوقعة! تفاصيل جديدة تشعل النقاش بين المستخدمين.",
    "لن تصدق ما حدث! واقعة غريبة تلفت انتباه المتابعين.",
    "خبر مثير للجدل! تساؤلات كثيرة بعد انتشار منشور غامض.",
    "كارثة رقمية تهدد الجميع! تحذيرات مثيرة تنتشر بسرعة عبر الإنترنت.",
    "صدمة كبيرة! إعلان مفاجئ يثير موجة من التعليقات والتساؤلات.",
    "أمر خطير يحدث الآن! منشورات متداولة دون تفاصيل مؤكدة.",
    "فضيحة تهز مواقع التواصل! اتهامات متداولة تثير الجدل.",
    "حدث لا يصدق! آلاف التعليقات بعد انتشار مقطع مثير للجدل.",
    "عاجل جدًا! تفاصيل مثيرة يتداولها المستخدمون وسط حالة من الترقب."
]


@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForSequenceClassification.from_pretrained(MP)
    model.eval()
    return tok, model
    

@st.cache_resource
def load_tfidf():
    path = os.path.join(os.path.dirname(__file__), "tfidf_logreg.joblib")
    return joblib.load(path)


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


st.title("📰 كاشف الأخبار العربية")
st.write("الصق نص الخبر، وهيقولك هل أسلوبه أقرب لمصدر موثوق ولا غير موثوق.")

col1, col2 = st.columns(2)

with col1:
    if st.button("📰 خبر رسمي"):
        st.session_state["news_text"] = random.choice(formal_news)

with col2:
    if st.button("🚨 خبر مثير"):
        st.session_state["news_text"] = random.choice(sensational_news)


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
        try:
            tf = load_tfidf()
            p_tf = float(tf["clf"].predict_proba(tf["vec"].transform([c]))[0][1])
        except Exception:
            p_tf = None
        if p_ok >= 0.5:
            confidence = p_ok * 100
            result = "موثوق"
            st.success(
                f"✅ \u2066{confidence:.1f}%\u2069 : أسلوب المصدر أقرب إلى مصادر موثوقة بنسبة"
            )
        else:
            confidence = (1 - p_ok) * 100
            result = "غير موثوق"
            st.error(
                f"⚠️ \u2066{confidence:.1f}%\u2069 : أسلوب المصدر أقرب إلى مصادر غير موثوقة بنسبة"
            )

        scan_data = {
            "news_text": text,
            "classification": result,
            "confidence": confidence
        }

        supabase.table("scan_history").insert(scan_data).execute()

        st.session_state["history"].append({
            "التاريخ والوقت": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "نص الخبر": text,
            "التصنيف": result,
            "النسبة": f"{confidence:.1f}%"
        })

        st.progress(p_ok)
        st.caption(
            f"\u2066{p_ok*100:.1f}%\u2069 : احتمالية أن يكون المصدر أقرب لمصادر موثوقة"
        )
        if p_tf is not None:
            st.subheader("مقارنة الموديلين")
            cmp_df = pd.DataFrame(
                [
                    ["AraBERT", "موثوق" if p_ok >= 0.5 else "غير موثوق", f"\u2066{max(p_ok, 1 - p_ok) * 100:.1f}%\u2069"],
                    ["TF-IDF + LogReg", "موثوق" if p_tf >= 0.5 else "غير موثوق", f"\u2066{max(p_tf, 1 - p_tf) * 100:.1f}%\u2069"],
                ],
                columns=["الموديل", "التصنيف", "النسبة"],
            )
            st.table(cmp_df)
            if (p_ok >= 0.5) != (p_tf >= 0.5):
                st.info("الموديلين اختلفوا في التصنيف، وده طبيعي لأن دقة كل واحد على مصادر جديدة حوالي 59% و63% فقط.")
        st.subheader("مؤشرات الأسلوب")

        ind = style_indicators(text)
        st.table(pd.DataFrame(ind.items(), columns=["المؤشر", "القيمة"]))

        st.caption(
            "النتيجة تقدير آلي مبني على أسلوب كتابة الخبر، وليست حكمًا نهائيًا. تحقق دائمًا من المصدر."
        )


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

response = (
    supabase.table("scan_history")
    .select("*")
    .order("created_at", desc=True)
    .execute()
)

if response.data:
    for r in response.data:
        c1, c2, c3, c4, c5 = st.columns([3, 6, 2, 2, 1])
        c1.write(str(r["created_at"])[:19].replace("T", " "))
        c2.write(r["news_text"][:120])
        c3.write(r["classification"])
        c4.write(f"{r['confidence']:.1f}%")

        if c5.button("🗑️", key=f"del_{r['id']}"):
            deleted = (
                supabase.table("scan_history")
                .delete()
                .eq("id", r["id"])
                .execute()
            )
            if deleted.data:
                st.rerun()
            else:
                st.error("الحذف ما اشتغلش، راجع صلاحيات Supabase (الخطوة 2).")

    history_df = pd.DataFrame(response.data).rename(columns={
        "created_at": "التاريخ والوقت",
        "news_text": "نص الخبر",
        "classification": "التصنيف",
        "confidence": "النسبة"
    })
    history_df["النسبة"] = history_df["النسبة"].apply(lambda x: f"{x:.1f}%")

    csv = history_df[["التاريخ والوقت", "نص الخبر", "التصنيف", "النسبة"]].to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="📥 تحميل سجل الفحص CSV",
        data=csv,
        file_name="news_check_history.csv",
        mime="text/csv"
    )

else:
    st.info("لا توجد عمليات فحص حتى الآن.")
