import streamlit as st
import pandas as pd
import json
from pydantic import BaseModel, Field
from typing import List
from google import genai
from google.genai import types

# ==========================================
# ตั้งค่าหน้าเว็บ (Page Config)
# ==========================================
st.set_page_config(
    page_title="Korean Slang to Thai Translator",
    page_icon="🇰🇷",
    layout="wide"
)

# ==========================================
# กำหนดโครงสร้างข้อมูลผลลัพธ์ (Structured Output)
# ==========================================
class ExampleSentence(BaseModel):
    korean: str = Field(description="ประโยคตัวอย่างภาษาเกาหลี")
    romanization: str = Field(description="คำอ่านภาษาไทย")
    thai_translation: str = Field(description="คำแปลภาษาไทย")

class SlangEntry(BaseModel):
    slang_word: str = Field(description="คำศัพท์ภาษาเกาหลี (คำสแลงหรือคำย่อ)")
    romanization: str = Field(description="คำอ่าน")
    origin_or_literal: str = Field(description="ที่มาของคำย่อ หรือความหมายตรงตัว")
    thai_meaning: str = Field(description="ความหมายในภาษาไทย")
    usage_context: str = Field(description="บริบทหรือระดับความสุภาพในการใช้ (เช่น ใช้กับเพื่อนสนิท, ใช้ในโซเชียล)")
    examples: List[ExampleSentence] = Field(
        description="ตัวอย่างประโยคการใช้คำศัพท์ อย่างน้อย 2 ประโยค และไม่เกิน 4 ประโยค",
        min_length=2,
        max_length=4
    )

class SlangAnalysisResult(BaseModel):
    results: List[SlangEntry]

# ==========================================
# ส่วนหัวของแอปพลิเคชัน (Header & Author Info)
# ==========================================
st.title("🇰🇷 แอปแปลคำศัพท์วัยรุ่นภาษาเกาหลีเป็นภาษาไทย")
st.markdown(
    "วิเคราะห์และแปลคำศัพท์สแลงเกาหลี คำย่ออินเทอร์เน็ต หรือประโยคที่มีศัพท์วัยรุ่น "
    "พร้อมอธิบายที่มา บริบทการใช้งาน และตัวอย่างประโยค 2–4 ประโยค"
)

# แสดงชื่อนิสิตใน Sidebar และด้านบนตามเงื่อนไขของงาน
with st.sidebar:
    st.header("👩‍💻 ข้อมูลผู้พัฒนา (Developer)")
    # >>> แก้ไขชื่อและรหัสนิสิตของคุณตรงนี้ <<<
    st.info("**ชื่อ-นามสกุล:** ณัฐชยา มีพวง\n\n**รหัสนิสิต:** 6840068522")
    
    st.divider()
    st.header("⚙️ ตั้งค่าการใช้งาน")
    num_examples = st.slider(
        "จำนวนประโยคตัวอย่างที่ต้องการ (2-4 ประโยค)",
        min_value=2,
        max_value=4,
        value=3
    )
    st.caption("ขับเคลื่อนด้วย Google Gemini API & Streamlit")

# ==========================================
# เชื่อมต่อ Google Gemini API ผ่าน Streamlit Secrets
# ==========================================
try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception:
    st.error("⚠️ ไม่พบ `GEMINI_API_KEY` กรุณาตั้งค่าใน Streamlit Secrets ก่อนใช้งาน")
    st.stop()

# ==========================================
# ฟังก์ชันเรียกใช้ Gemini API
# ==========================================
def analyze_korean_slang(input_text: str, example_count: int) -> pd.DataFrame:
    system_instruction = f"""
    คุณคือผู้เชี่ยวชาญด้านภาษาเกาหลี วัฒนธรรม K-Pop/K-Series และภาษาสแลงวัยรุ่นเกาหลี (신조어 / 줄임말) 
    ที่มีความสามารถในการแปลเป็นภาษาไทยได้อย่างเป็นธรรมชาติ เข้าใจง่าย และทันสมัย

    หน้าที่ของคุณ:
    1. รับข้อความหรือรายการคำศัพท์ภาษาเกาหลีจากผู้ใช้
    2. หากผู้ใช้ป้อนเป็น "ประโยคยาว" หรือ "บทสนทนา" ให้สกัดคำศัพท์สแลงวัยรุ่นหรือคำย่อที่ปรากฏในข้อความนั้นออกมาทั้งหมด
    3. หากผู้ใช้ป้อนเป็น "คำศัพท์เดี่ยว" หรือ "รายการคำศัพท์" ให้วิเคราะห์คำศัพท์เหล่านั้นทุกคำ
    4. สำหรับแต่ละคำศัพท์ ให้ระบุ:
       - คำศัพท์สแลงภาษาเกาหลี
       - คำอ่าน (เขียนคำอ่านภาษาไทยให้ออกเสียงใกล้เคียงเจ้าของภาษา)
       - ที่มาของคำ (เช่น มาจากคำเต็มว่าอะไร หรือมีที่มาจากอะไร)
       - ความหมายภาษาไทยที่วัยรุ่นไทยเข้าใจง่าย
       - บริบทการใช้งาน (เช่น ใช้ชม ใช้แซว ใช้ในแชท ห้ามใช้กับผู้ใหญ่ ฯลฯ)
       - ยกตัวอย่างประโยคการใช้คำนั้นจำนวน {example_count} ประโยค (ต้องอยู่ระหว่าง 2 ถึง 4 ประโยคเท่านั้น) โดยแต่ละประโยคต้องมีทั้งภาษาเกาหลี คำอ่าน และคำแปลภาษาไทย
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=f"ช่วยวิเคราะห์และแปลคำศัพท์สแลงเกาหลีจากข้อมูลต่อไปนี้:\n{input_text}",
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=SlangAnalysisResult,
            temperature=0.4,
        ),
    )

    parsed_data = json.loads(response.text)
    rows = []

    for item in parsed_data.get("results", []):
        # จัดรูปแบบตัวอย่างประโยค 2-4 ประโยคให้อ่านง่ายในตาราง
        formatted_examples = []
        for idx, ex in enumerate(item.get("examples", []), start=1):
            formatted_examples.append(
                f"{idx}. {ex['korean']} ({ex['romanization']})\n   แปล: {ex['thai_translation']}"
            )
        
        rows.append({
            "คำศัพท์วัยรุ่นหรือคำย่อ (Korean)": item["slang_word"],
            "คำอ่าน": item["romanization"],
            "ที่มา / คำเต็ม": item["origin_or_literal"],
            "ความหมายภาษาไทย": item["thai_meaning"],
            "บริบทการใช้งาน": item["usage_context"],
            f"ตัวอย่างประโยค ({len(item.get('examples', []))} ประโยค)": "\n\n".join(formatted_examples)
        })

    return pd.DataFrame(rows)

def render_vertical_slang_tables(df: pd.DataFrame):
  records = df.to_dict(orient="records")
  if not records:
    return

  per_row = 3
  for start in range(0, len(records), per_row):
    chunk = records[start : start + per_row]
    cols = st.columns(len(chunk))

    for col, row in zip(cols, chunk):
      with col:
        word_title = row.get("คำศัพท์วัยรุ่นหรือคำย่อ (Korean)", "-")
        st.markdown(f"#### {word_title}")

        vertical_df = pd.DataFrame([
            {"หัวข้อ": k, "รายละเอียด": v}
            for k, v in row.items()
            if k != "คำศัพท์วัยรุ่นหรือคำย่อ (Korean)"
        ])
        st.table(vertical_df)

# ==========================================
# ส่วนรับ Input จากผู้ใช้ (Tab พิมพ์ข้อความ vs อัปโหลดไฟล์)
# ==========================================
tab1, tab2 = st.tabs(["✍️ พิมพ์คำศัพท์ / ประโยค", "📁 อัปโหลดไฟล์ CSV / Excel"])

with tab1:
    sample_prompt = "รบกวนแปลคำว่า: 갓생, 뇌절, TMI, 킹받네 และประโยค '오늘 완전 럭키비키잖아!'"
    user_text = st.text_area(
        "ป้อนคำศัพท์สแลงเกาหลี (คั่นด้วยจุลภาคหรือขึ้นบรรทัดใหม่) หรือวางประโยคภาษาเกาหลี:",
        placeholder=sample_prompt,
        height=120
    )
    submit_text = st.button("🔍 วิเคราะห์และแปลคำศัพท์", type="primary", key="btn_text")

    if submit_text:
        if not user_text.strip():
            st.warning("กรุณากรอกคำศัพท์หรือข้อความภาษาเกาหลีก่อนกดแปลครับ")
        else:
            with st.spinner("กำลังวิเคราะห์คำศัพท์และสร้างตัวอย่างประโยค..."):
                try:
                    df_result = analyze_korean_slang(user_text, num_examples)
                    if df_result.empty:
                        st.info("ไม่พบคำศัพท์สแลงวัยรุ่นในข้อความที่ระบุ")
                    else:
                        st.success(f"วิเคราะห์เสร็จสิ้น! พบคำศัพท์สแลงทั้งหมด {len(df_result)} คำ")
                        render_vertical_slang_tables(df_result)

                        # ปุ่มดาวน์โหลดผลลัพธ์เป็น CSV
                        csv_data = df_result.to_csv(index=False).encode("utf-8-sig")
                        st.download_button(
                            label="📥 ดาวน์โหลดตารางผลลัพธ์ (CSV)",
                            data=csv_data,
                            file_name="korean_slang_translation.csv",
                            mime="text/csv"
                        )
                except Exception as e:
                    st.error(f"เกิดข้อผิดพลาดในการประมวลผล: {e}")

with tab2:
    st.markdown("อัปโหลดไฟล์ `.csv` หรือ `.xlsx` ที่มีคอลัมน์คำศัพท์หรือประโยคภาษาเกาหลี")
    uploaded_file = st.file_uploader("เลือกไฟล์ของคุณ", type=["csv", "xlsx"])

    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df_input = pd.read_csv(uploaded_file)
            else:
                df_input = pd.read_excel(uploaded_file)

            st.write("ตัวอย่างข้อมูลจากไฟล์ที่อัปโหลด:")
            render_vertical_slang_tables(df_file_result)

            target_col = st.selectbox("เลือกคอลัมน์ที่เก็บคำศัพท์หรือข้อความภาษาเกาหลี:", df_input.columns)
            submit_file = st.button("🚀 แปลคำศัพท์จากไฟล์", type="primary", key="btn_file")

            if submit_file:
                words_list = df_input[target_col].dropna().astype(str).tolist()
                combined_text = "\n".join(words_list)
                with st.spinner("กำลังวิเคราะห์ข้อมูลจากไฟล์..."):
                    df_file_result = analyze_korean_slang(combined_text, num_examples)
                    st.success("ประมวลผลไฟล์เรียบร้อยแล้ว!")
                    st.dataframe(df_file_result, use_container_width=True, hide_index=True)

                    csv_file_data = df_file_result.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 ดาวน์โหลดผลลัพธ์ (CSV)",
                        data=csv_file_data,
                        file_name="korean_slang_batch_result.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"ไม่สามารถอ่านไฟล์ได้: {e}")
          
