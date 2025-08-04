# Email Spam Classification with Vector Database

Một hệ thống phân loại email spam/ham sử dụng embedding vectors và FAISS để tìm kiếm tương tự, được triển khai với giao diện Streamlit.

App: https://lampt224321-mail-classification-streamlit-streamlit-app-vgs16d.streamlit.app/


## 🌟 Tính năng chính

- **Phân loại real-time**: Phân loại email spam/ham ngay lập tức
- **Vector Database**: Sử dụng FAISS để tìm kiếm tương tự hiệu quả
- **K-NN Classification**: Phân loại dựa trên k láng giềng gần nhất
- **Giao diện web**: Streamlit app thân thiện với người dùng
- **Batch Processing**: Phân loại hàng loạt emails từ CSV
- **Visualizations**: Biểu đồ trực quan cho kết quả và độ tin cậy

## 🏗️ Kiến trúc hệ thống

```
📧 Email Input
    ↓
🔤 Text Preprocessing
    ↓
🧠 Embedding Model (multilingual-e5-base)
    ↓
📊 Vector Database (FAISS)
    ↓
🔍 K-NN Search
    ↓
🗳️ Majority Vote
    ↓
📋 Classification Result
```

## 📁 Cấu trúc thư mục

```
email_classification_project/
├── 📄 requirements.txt          # Dependencies
├── ⚙️ config.py               # Cấu hình chung
├── 📂 data/                   # Thư mục dữ liệu
│   └── 2cls_spam_text_cls.csv
├── 🤖 models/                 # Models
│   ├── embedding_model.py     # Model embedding
│   └── classifier.py         # Logic phân loại
├── 🛠️ utils/                  # Tiện ích
│   ├── data_processor.py     # Xử lý dữ liệu
│   └── vector_db.py         # Vector database
├── 🎯 training/               # Training pipeline
│   └── train_model.py       # Script training
├── 🌐 streamlit_app.py        # Web application
├── 💾 saved_models/           # Models đã train
└── 📖 README.md
```

## 🚀 Cài đặt và sử dụng

### 1. Cài đặt môi trường

```bash
# Clone repository
git clone <repository-url>
cd email_classification_project

# Tạo virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate     # Windows

# Cài đặt dependencies
pip install -r requirements.txt
```

### 2. Chuẩn bị dữ liệu

Đặt file dataset `2cls_spam_text_cls.csv` vào thư mục `data/`. File CSV cần có 2 cột:
- `Message`: Nội dung email
- `Category`: Nhãn (spam/ham)

### 3. Training model

```bash
python training/train_model.py
```

Quá trình training sẽ:
- Load và preprocess dữ liệu
- Tạo embeddings cho tất cả emails
- Xây dựng FAISS index
- Đánh giá model trên test set
- Lưu model artifacts

### 4. Chạy web application

```bash
streamlit run streamlit_app.py
```

Truy cập `http://localhost:8501` để sử dụng giao diện web.

## 📊 Chi tiết các file

### `config.py`
Chứa tất cả cấu hình của dự án:
- Model settings (model name, batch size, embedding dimension)
- File paths và thư mục
- Hyperparameters cho training và classification

### `models/embedding_model.py`
**Class EmbeddingModel**: Quản lý model embedding
- Load pre-trained transformer model (multilingual-e5-base)
- Generate embeddings cho text với average pooling
- Normalize vectors cho cosine similarity
- Batch processing để tối ưu performance

### `models/classifier.py`
**Class KNNClassifier**: Logic phân loại chính
- K-NN classification với FAISS search
- Majority voting cho final prediction
- Confidence score calculation
- Batch prediction support

### `utils/data_processor.py`
**Class DataProcessor**: Xử lý dữ liệu
- Load và validate dataset
- Text preprocessing
- Train/test split với stratification
- Label encoding
- Metadata generation

### `utils/vector_db.py`
**Class VectorDatabase**: Quản lý vector database
- FAISS index operations (create, save, load)
- Vector similarity search
- Index optimization cho datasets lớn
- Database statistics và validation

### `training/train_model.py`
Pipeline training hoàn chỉnh:
- End-to-end training workflow
- Model evaluation với multiple k values
- Error analysis và detailed metrics
- Save tất cả artifacts cần thiết

### `streamlit_app.py`
Web application chính:
- Single email classification
- Batch classification từ CSV
- Interactive visualizations
- Model performance dashboard
- Example emails để test

## 🎯 Sử dụng API

### Phân loại single email

```python
from models.embedding_model import EmbeddingModel
from models.classifier import KNNClassifier
from utils.vector_db import VectorDatabase

# Load model
vector_db = VectorDatabase()
vector_db.load_index()
embedding_model = EmbeddingModel()
classifier = KNNClassifier(vector_db.index, vector_db.metadata, embedding_model)

# Classify
text = "FREE!! Win $1000 NOW!"
prediction, neighbors, confidence = classifier.predict(text, k=3)
print(f"Prediction: {prediction}")
```

### Batch classification

```python
texts = ["Email 1", "Email 2", "Email 3"]
predictions = classifier.predict_batch(texts, k=3)
```

## 📈 Performance

Model sử dụng **multilingual-e5-base** với các đặc điểm:
- **Embedding dimension**: 768
- **Max sequence length**: 512 tokens
- **Language support**: Multilingual (bao gồm tiếng Việt)
- **Accuracy**: ~95%+ trên test set (phụ thuộc vào dataset)

### Tối ưu performance:
- **Batch processing** cho embedding generation
- **FAISS IndexFlatIP** cho cosine similarity search
- **GPU acceleration** support (nếu có)
- **Caching** trong Streamlit app

## 🔧 Cấu hình nâng cao

### Thay đổi model embedding

Trong `config.py`:
```python
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # Model khác
```

### Tối ưu FAISS index

Cho datasets lớn (>10K samples):
```python
# Trong utils/vector_db.py
vector_db.create_optimized_index(embeddings, metadata, use_gpu=True)
```

### Custom preprocessing

Thêm preprocessing steps trong `utils/data_processor.py`:
```python
def preprocess_text(self, text):
    # Custom preprocessing logic
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text
```

## 🐛 Troubleshooting

### Lỗi thường gặp:

**1. CUDA out of memory**
```python
# Giảm batch size trong config.py
BATCH_SIZE = 16  # thay vì 32
```

**2. Model not found**
```bash
# Chạy training trước
python training/train_model.py
```

**3. FAISS installation issues**
```bash
# CPU version
pip install faiss-cpu

# GPU version (nếu có CUDA)
pip install faiss-gpu
```

## 📝 TODO / Cải tiến

- [ ] Support thêm models embedding khác
- [ ] Real-time monitoring và logging
- [ ] A/B testing framework
- [ ] REST API endpoints
- [ ] Docker containerization
- [ ] Model versioning và MLOps
- [ ] Advanced preprocessing (spell check, language detection)
- [ ] Multi-class classification support
