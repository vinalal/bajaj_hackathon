# Bill Extraction API

An AI-powered bill/invoice data extraction system that uses GPT-4 Vision to extract line items from medical bills and invoices with high accuracy.

## 🎯 Problem Statement

Extract line item details from bills including:
- Individual item amounts (net amount post discounts)
- Item rates and quantities
- Page-wise organization
- Sub-totals and final totals
- Fraud detection (font inconsistencies, whitener marks, alterations)

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Bill Extraction API                           │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────────┐    ┌────────────────┐  │
│  │  FastAPI    │───▶│  Document       │───▶│  GPT-4 Vision  │  │
│  │  Endpoint   │    │  Preprocessor   │    │  Extractor     │  │
│  └─────────────┘    └─────────────────┘    └────────────────┘  │
│         │                   │                      │            │
│         │           ┌───────┴───────┐              │            │
│         │           │  Image        │              │            │
│         │           │  Enhancement  │              │            │
│         │           │  - Contrast   │              │            │
│         │           │  - Sharpness  │              │            │
│         │           │  - PDF→Image  │              │            │
│         │           └───────────────┘              │            │
│         │                                          │            │
│         ▼                                          ▼            │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                  Response Generator                      │   │
│  │  - Structured JSON output                                │   │
│  │  - Token usage tracking                                  │   │
│  │  - Fraud indicator reporting                             │   │
│  │  - Validation & deduplication                            │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Features

### Core Extraction
- **Page-wise extraction**: Handles multi-page documents (PDFs, multi-page bills)
- **Line item extraction**: Extracts item name, amount, rate, and quantity
- **Smart inference**: Infers missing values from available data
- **Deduplication**: Prevents double-counting of items

### Preprocessing
- **Image enhancement**: Contrast and sharpness improvement
- **PDF support**: Converts PDF pages to high-resolution images
- **Format detection**: Automatically handles PNG, JPG, WEBP, PDF

### Fraud Detection
- Font inconsistency detection
- Whitener/correction marks
- Overwriting detection
- Alignment anomalies
- Suspicious erasures

### Token Tracking
- Tracks input/output tokens across all LLM calls
- Provides cumulative token usage in response

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/your-username/bill-extraction-api.git
cd bill-extraction-api

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
# Create .env file with:
# OPENAI_API_KEY=your_api_key_here
# OPENAI_MODEL=gpt-4o
```

## 🔧 Configuration

Create a `.env` file in the project root:

```env
# Required
OPENAI_API_KEY=your_openai_api_key_here

# Optional
OPENAI_MODEL=gpt-4o
HOST=0.0.0.0
PORT=8000
```

## 🏃 Running the API

### Development
```bash
python main.py
# or
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Production
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Docker
```bash
docker build -t bill-extraction-api .
docker run -p 8000:8000 -e OPENAI_API_KEY=your_key bill-extraction-api
```

## 📡 API Usage

### Endpoint: POST /extract-bill-data

**Request:**
```json
{
    "document": "https://example.com/bill.png"
}
```

**Response:**
```json
{
    "is_success": true,
    "token_usage": {
        "total_tokens": 13000,
        "input_tokens": 5000,
        "output_tokens": 8000
    },
    "data": {
        "pagewise_line_items": [
            {
                "page_no": "1",
                "page_type": "Bill Detail",
                "bill_items": [
                    {
                        "item_name": "Livi 300mg Tab",
                        "item_amount": 448.00,
                        "item_rate": 32.00,
                        "item_quantity": 14.00
                    },
                    {
                        "item_name": "Metnuro",
                        "item_amount": 124.03,
                        "item_rate": 17.72,
                        "item_quantity": 7.00
                    }
                ]
            }
        ],
        "total_item_count": 2,
        "final_total": 572.03,
        "fraud_indicators": null
    }
}
```

## 🧪 Testing

```bash
# Run with sample document
curl -X POST "http://localhost:8000/extract-bill-data" \
  -H "Content-Type: application/json" \
  -d '{"document": "YOUR_DOCUMENT_URL"}'
```

## 📊 Model Stack

| Component | Technology |
|-----------|------------|
| API Framework | FastAPI |
| LLM | GPT-4 Vision (gpt-4o) |
| Image Processing | Pillow, PyMuPDF |
| HTTP Client | httpx (async) |
| Validation | Pydantic v2 |

## 🔍 Differentiators

### 1. Preprocessing Pipeline
- Automatic contrast enhancement
- Sharpness optimization
- High-resolution PDF conversion (2x scale)

### 2. Fraud Detection
- Detects font inconsistencies
- Identifies whitener/correction marks
- Flags alignment anomalies
- Reports confidence scores

### 3. Smart Validation
- Automatic deduplication
- Missing value inference
- Data consistency checks

### 4. Low Latency
- Async document fetching
- Optimized image encoding
- Single LLM call per page

## 📁 Project Structure

```
├── main.py              # FastAPI application
├── models.py            # Pydantic models
├── extractor.py         # Bill extraction logic
├── requirements.txt     # Python dependencies
├── README.md            # Documentation
├── Dockerfile           # Container configuration
└── .env                 # Environment variables (not committed)
```

## ⚠️ Limitations

- Requires OpenAI API key (paid service)
- Vision API costs apply per image
- Handwritten text may have lower accuracy
- Very low quality images may fail extraction

## 📈 Performance Tips

1. Use high-resolution images (300+ DPI)
2. Ensure good lighting and contrast in scanned documents
3. Avoid heavily compressed images
4. PDFs should have text layers when possible

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📄 License

This project is created for the Bajaj Finserv Health Hackathon (HackRx).

---

**Team:** IIT Bombay
**Hackathon:** Bajaj Finserv Health - Bill Extraction Challenge

