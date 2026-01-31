import streamlit as st
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import chromadb
from pathlib import Path
import tempfile
import os
from modelByHand import add_feature_image_hand, searchByImage_hand, extract_flower_features

# Tiêu đề ứng dụng
st.set_page_config(page_title="Image Search Engine", layout="wide")
st.title("🔍 Image Search Engine")
st.markdown("Tải ảnh lên để tìm kiếm những ảnh tương tự trong database")

# Khởi tạo models và databases
@st.cache_resource
def load_clip_model():
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor

@st.cache_resource
def load_chroma_dbs():
    # Database cho CLIP
    client_clip = chromadb.PersistentClient(path="./chroma_db")
    collection_clip = client_clip.get_collection("images")
    
    # Database cho Handmade model
    client_hand = chromadb.PersistentClient(path="./chroma_db_hand")
    collection_hand = client_hand.get_or_create_collection("images_handmade", metadata={"hnsw:space": "l2"})
    
    return collection_clip, collection_hand

# Load models và databases
try:
    model_clip, processor_clip = load_clip_model()
    collection_clip, collection_hand = load_chroma_dbs()
    st.success("✅ Đã load models và databases thành công!")
except Exception as e:
    st.error(f"❌ Lỗi khi load models/databases: {e}")
    st.stop()

# Hàm trích xuất features cho CLIP
def extract_image_features_clip(image_path):
    """Trích xuất features từ ảnh sử dụng CLIP"""
    image = Image.open(image_path)
    image_inputs = processor_clip(images=image, return_tensors="pt")
    image_features = model_clip.get_image_features(**image_inputs)
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    embedding = image_features.squeeze().tolist()
    return embedding

# Hàm trích xuất features cho Handmade model
def extract_image_features_handmade(image_path):
    """Trích xuất features từ ảnh sử dụng Handmade model"""
    features = extract_flower_features(image_path)
    from sklearn.preprocessing import normalize
    embedding = normalize([features])[0].tolist()
    return embedding

# Hàm tìm kiếm
def search_similar_images(query_image_path, algorithm, n_results=4):
    """Tìm kiếm ảnh tương tự sử dụng thuật toán được chọn"""
    if algorithm == "CLIP":
        embedding = extract_image_features_clip(query_image_path)
        collection = collection_clip
    else:  # Handmade
        embedding = extract_image_features_handmade(query_image_path)
        collection = collection_hand
    
    results = collection.query(
        query_embeddings=[embedding],
        n_results=n_results,
        include=["distances", "metadatas"]
    )
    return results

# Sidebar
st.sidebar.header("⚙️ Cài đặt tìm kiếm")

# Ô chọn thuật toán
algorithm = st.sidebar.selectbox(
    "Chọn thuật toán tìm kiếm",
    options=["CLIP", "Handmade Features"],
    index=0,
    help="CLIP: Sử dụng model AI tiên tiến\nHandmade Features: Sử dụng đặc trưng trích xuất thủ công"
)

# Hiển thị thông tin về thuật toán được chọn
if algorithm == "CLIP":
    st.sidebar.info("🤖 **CLIP Model**: Sử dụng AI để hiểu nội dung ảnh")
else:
    st.sidebar.info("🔧 **Handmade Features**: Sử dụng đặc trưng màu sắc, kết cấu, hình dạng")

# Slider để chọn số lượng kết quả
num_results = st.sidebar.slider(
    "Số lượng kết quả muốn hiển thị",
    min_value=1,
    max_value=10,
    value=4
)

# Ô tải ảnh lên
st.sidebar.header("📤 Tải ảnh lên")
uploaded_file = st.sidebar.file_uploader(
    "Chọn một ảnh để tìm kiếm",
    type=['jpg', 'jpeg', 'png', 'bmp'],
    help="Tải lên ảnh JPG, JPEG, PNG hoặc BMP"
)

# Main content
col1, col2 = st.columns([1, 2])

with col1:
    if uploaded_file is not None:
        # Hiển thị ảnh đã tải lên
        st.subheader("Ảnh của bạn")
        image = Image.open(uploaded_file)
        st.image(image, caption="Ảnh đã tải lên", use_container_width=True)
        
        # Hiển thị thông tin thuật toán
        st.info(f"**Thuật toán đang sử dụng:** {algorithm}")
        
        # Lưu ảnh tạm thời
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            image.save(tmp_file.name, format="JPEG")
            temp_path = tmp_file.name
        
        # Nút tìm kiếm
        if st.button("🔍 Tìm kiếm ảnh tương tự", type="primary", use_container_width=True):
            with st.spinner(f"Đang tìm kiếm ảnh tương tự với {algorithm}..."):
                try:
                    results = search_similar_images(temp_path, algorithm, num_results)
                    
                    # Hiển thị thống kê
                    col1.metric("Thuật toán", algorithm)
                    col1.metric("Số kết quả", len(results['metadatas'][0]))
                    
                    if results['metadatas'][0]:
                        # Hiển thị kết quả
                        with col2:
                            st.subheader(f"🎯 Kết quả tìm kiếm ({algorithm})")
                            
                            # Tạo grid để hiển thị ảnh
                            cols = st.columns(2)
                            
                            for i, (metadata, distance) in enumerate(zip(results['metadatas'][0], results['distances'][0])):
                                img_path = metadata['url']
                                
                                if os.path.exists(img_path):
                                    with cols[i % 2]:
                                        # Tính điểm tương đồng (khác nhau tùy thuật toán)
                                        if algorithm == "CLIP":
                                            similarity_score = 1 - distance
                                        else:
                                            similarity_score = 1 / (1 + distance)  # Chuyển đổi cho handmade
                                        
                                        st.image(
                                            img_path,
                                            caption=f"Độ tương đồng: {similarity_score:.3f}",
                                            use_container_width=True
                                        )
                                        st.caption(f"📁 {Path(img_path).name}")
                                        st.progress(float(similarity_score))
                                else:
                                    with cols[i % 2]:
                                        st.warning(f"Không tìm thấy ảnh: {img_path}")
                    else:
                        st.warning("Không tìm thấy ảnh tương tự nào!")
                        
                except Exception as e:
                    st.error(f"Lỗi khi tìm kiếm: {e}")
                    st.error("Hãy đảm bảo database đã được xây dựng cho thuật toán này")
                finally:
                    # Dọn dẹp file tạm
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
    else:
        st.info("👈 Vui lòng tải ảnh lên từ sidebar để bắt đầu tìm kiếm")

# Thông tin về databases
st.sidebar.markdown("---")
st.sidebar.subheader("ℹ️ Thông tin databases")

try:
    clip_count = collection_clip.count()
    hand_count = collection_hand.count()
    
    st.sidebar.write(f"📊 **CLIP Database:** {clip_count} ảnh")
    st.sidebar.write(f"📊 **Handmade Database:** {hand_count} ảnh")
    
    # Hiển thị thanh tiến trình
    total = clip_count + hand_count
    if total > 0:
        clip_percent = (clip_count / total) * 100
        hand_percent = (hand_count / total) * 100
        st.sidebar.progress(clip_count / total, text=f"CLIP: {clip_count} ({clip_percent:.1f}%)")
        st.sidebar.progress(hand_count / total, text=f"Handmade: {hand_count} ({hand_percent:.1f}%)")
    
except Exception as e:
    st.sidebar.error("Không thể lấy thông tin databases")

# Hướng dẫn sử dụng
with st.expander("📖 Hướng dẫn sử dụng & So sánh thuật toán"):
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.markdown("""
        ### 🤖 CLIP Model
        **Ưu điểm:**
        - Hiểu được ngữ nghĩa ảnh
        - Tốt với ảnh phức tạp
        - Nhận diện được concept
        
        **Nhược điểm:**
        - Cần GPU để train
        - Nặng về tính toán
        """)
    
    with col_info2:
        st.markdown("""
        ### 🔧 Handmade Features
        **Ưu điểm:**
        - Nhẹ, chạy nhanh
        - Giải thích được
        - Không cần GPU
        
        **Nhược điểm:**
        - Khó capture ngữ nghĩa
        - Cần feature engineering
        """)
    
    st.markdown("""
    ### 🎯 Cách sử dụng:
    1. **Chọn thuật toán** từ dropdown
    2. **Tải ảnh lên** từ sidebar
    3. **Điều chỉnh số kết quả** bằng slider
    4. **Nhấn nút tìm kiếm** để bắt đầu
    """)

# CSS để tùy chỉnh giao diện
st.markdown("""
<style>
    .stButton button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .stButton button:hover {
        background-color: #45a049;
        transform: scale(1.02);
    }
    .algorithm-info {
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .clip-algorithm {
        background-color: #e3f2fd;
        border-left: 4px solid #2196F3;
    }
    .handmade-algorithm {
        background-color: #f3e5f5;
        border-left: 4px solid #9C27B0;
    }
</style>
""", unsafe_allow_html=True)