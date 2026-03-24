import streamlit as st
import datetime
import yaml
import os
import sys
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassificationModel

# Dynamic Hadoop Bug Fix for Windows
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

st.set_page_config(page_title="Trợ Lý AI Không Khí", page_icon="🤖", layout="centered")

@st.cache_resource
def load_spark():
    # Cache Spark Session initialization
    spark = SparkSession.builder \
        .appName("StreamlitAQIPredictor") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark

@st.cache_resource
def load_model():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    model_path = config["model"]["path"]
    
    # Check fallback path
    safe_path = model_path + "_safe"
    if os.path.exists(safe_path) and not os.path.exists(os.path.join(model_path, "metadata")):
        model_path = safe_path
        
    # We must ensure pySpark model is present
    if not os.path.exists(model_path) and not os.path.exists(safe_path):
        return None
        
    model = RandomForestClassificationModel.load(model_path)
    return model

# CSS styling for chat
st.markdown("""
<style>
    .stChatMessage { padding: 1rem; border-radius: 10px; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)

st.title("🤖 Trợ Lý AI Dự Báo Không Khí (AQI)")
st.caption("Chatbot sử dụng Apache Spark MLlib & Random Forest để phán đoán bụi mịn QCVN 05:2023/BTNMT")

spark = load_spark()
rf_model = load_model()

if rf_model is None:
    st.error("Không tìm thấy bộ não AI (Model)! Vui lòng chạy lệnh `python src/train.py` trước.")
    st.stop()

# --- CHATBOT STATE MANAGEMENT ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "👋 Chào bạn! Mình là Trợ lý AI Dự Báo Chất Lượng Không Khí (AQI).\n\nĐể bắt đầu phân tích, bạn muốn kiểm tra luồng không khí ở **Tỉnh/Thành phố** nào? *(Ví dụ: Hà Nội, Hồ Chí Minh, Đà Nẵng, Hải Phòng...)*"}
    ]
if "step" not in st.session_state:
    st.session_state.step = "CITY"
if "user_data" not in st.session_state:
    st.session_state.user_data = {"city": None, "lat": None, "lon": None, "pm25": None, "hour": None}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

# Coordinate Dictionary for layman's UX
cities = {
    "hà nội": (21.0285, 105.8048),
    "hồ chí minh": (10.7626, 106.6601),
    "sài gòn": (10.7626, 106.6601),
    "hcm": (10.7626, 106.6601),
    "đà nẵng": (16.0544, 108.2022),
    "hải phòng": (20.8648, 106.6835),
    "cần thơ": (10.0452, 105.7469),
    "huế": (16.4637, 107.5905),
    "nha trang": (12.2388, 109.1967),
    "vũng tàu": (10.3460, 107.0843),
    "đà lạt": (11.9404, 108.4583),
    "quảng ninh": (20.9505, 107.0734),
    "thanh hóa": (19.8055, 105.7725),
    "vinh": (18.6733, 105.6813),
    "buôn ma thuột": (12.6667, 108.0383)
}

if prompt := st.chat_input("Nhập câu trả lời của bạn vào đây..."):
    # Render user prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # --- LOGIC MATRICES ---
    if st.session_state.step == "CITY":
        city_key = prompt.lower().strip()
        matched = False
        for k in cities.keys():
            if k in city_key:
                st.session_state.user_data["city"] = k.title()
                st.session_state.user_data["lat"], st.session_state.user_data["lon"] = cities[k]
                matched = True
                break
                
        if matched:
            st.session_state.step = "PM25"
            reply = f"📍 Tuyệt vời, bộ định vị đã kéo được tọa độ không gian tĩnh của **{st.session_state.user_data['city']}**.\n\nBây giờ bạn cho mình biết Chỉ số nồng độ bụi mịn PM2.5 hiện hành quy mô phòng thí nghiệm bạn đo được/ước lượng ở đó là bao nhiêu nhé? *(Ví dụ: 15.5 hoặc 45)*"
        else:
            reply = "🤔 Hmm, mình chưa tìm thấy thành phố này trong trạm vệ tinh để lấy Vị trí địa lý. Bạn vui lòng nhập lại các thành phố phổ thông (Hà Nội, Sài Gòn, Đà Nẵng, Hải Phòng, Cần Thơ...) nha!"
            
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)
            st.rerun()
            
    elif st.session_state.step == "PM25":
        try:
            val = float(prompt)
            st.session_state.user_data["pm25"] = val
            st.session_state.step = "HOUR"
            reply = f"💨 Đã nạp chỉ số PM2.5: **{val} µg/m³** vào buồng đợi.\n\nCâu cuối cùng nè, bạn muốn xin dự báo vào **Khung giờ nào** trong ngày hôm nay? *(Nhập 1 số nguyên chuẩn từ 0 đến 23)*:"
        except:
            reply = "😅 Nồng độ PM2.5 vui lòng ấn bằng con số giúp mình nha (ví dụ: 12, 15.5, 40)!"
            
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)
            st.rerun()
            
    elif st.session_state.step == "HOUR":
        text_prompt = prompt.lower().strip()
        val = None
        if text_prompt in ["hiện tại", "bây giờ", "lúc này", "now", "ngay bây giờ", "hôm nay"]:
            val = datetime.datetime.now().hour
        else:
            try:
                val = int(prompt)
            except:
                pass
                
        if val is not None:
            if 0 <= val <= 23:
                st.session_state.user_data["hour"] = float(val)
                st.session_state.step = "PREDICT"
                reply = f"⏰ Đã chốt múi giờ: **{val}:00**.\n\n⏳ Hệ thống đang chuyển ma trận dữ liệu về cho bộ não Trí Tuệ Nhân Tạo (Apache Spark Mllib). Bạn đợi khoảng 2-3 giây nhé..."
            else:
                reply = "Khung giờ trong ngày chỉ nhận số nguyên từ 0 đến 23 thôi nha bạn!"
                st.session_state.messages.append({"role": "assistant", "content": reply})
                with st.chat_message("assistant"):
                    st.markdown(reply)
                st.stop()
        else:
            reply = "😅 Khúc này nếu lười gõ số, bạn cứ bảo 'hiện tại' hoặc 'bây giờ' là máy tự hiểu nha. Hoặc nhập một CON SỐ mốc giờ cụ thể (ví dụ: 8, 14, 21)."
            st.session_state.messages.append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.markdown(reply)
            st.stop()
            
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)
            
        # --- PYSPARK DATAFRAME INFERENCE ---
        lat = st.session_state.user_data["lat"]
        lon = st.session_state.user_data["lon"]
        pm25 = st.session_state.user_data["pm25"]
        hour = st.session_state.user_data["hour"]
        
        today = datetime.datetime.now()
        day_of_week = today.isoweekday()
        spark_dow_map = {7: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7}
        spark_day_of_week = float(spark_dow_map[day_of_week])
        month = float(today.month)
        
        input_data = [(lat, lon, pm25, month, spark_day_of_week, hour)]
        schema = ["latitude", "longitude", "value_raw", "month", "day_of_week", "hour"]
        
        df = spark.createDataFrame(input_data, schema=schema)
        assembler = VectorAssembler(inputCols=schema, outputCol="features")
        featured_df = assembler.transform(df)
        
        # PREDICTION
        predictions = rf_model.transform(featured_df)
        pred_val = predictions.select("prediction").collect()[0][0]
        
        aqi_labels = {0.0: "TỐT (Good) 🍀", 1.0: "TRUNG BÌNH (Moderate) ⚠️", 2.0: "XẤU (Poor) ☣️"}
        aqi_colors = {0.0: "#28a745", 1.0: "#ffc107", 2.0: "#dc3545"}
        
        predicted_aqi = aqi_labels.get(pred_val, "Không xác định")
        color = aqi_colors.get(pred_val, "black")
        
        final_reply = f"""
<div style='background-color:#f8f9fa; padding:20px; border-radius:10px; border-left: 5px solid {color}'>
    <h3 style='margin-top:0;'>🎉 BÁO CÁO PHÂN TÍCH TỪ AI:</h3>
    <ul>
        <li><b>Vị trí:</b> {st.session_state.user_data['city']} <i>(Lat/Lon đã được ẩn ngầm)</i></li>
        <li><b>Thời điểm:</b> Buổi {int(hour)}:00 giờ hôm nay</li>
        <li><b>Vi hạt khói bụi (PM2.5):</b> {pm25} µg/m³</li>
    </ul>
    Khuyến cáo môi trường sinh hoạt khắt khe (QCVN 05:2023):<br>
    👉 <strong style='color:{color}; font-size: 26px'>{predicted_aqi}</strong>
</div>

🔄 Nếu bạn muốn kiểm tra thử một thời điểm khác, hoặc ở một thành phố khác... Hãy gõ tên **thành phố mới** của bạn vào bên dưới để tụi mình xem lại từ đầu nhé! 👇
        """
        
        st.session_state.messages.append({"role": "assistant", "content": final_reply})
        with st.chat_message("assistant"):
            st.markdown(final_reply, unsafe_allow_html=True)
            
        # Reset state to allow a new flow!
        st.session_state.step = "CITY"
