"""
Bill Extraction API - FastAPI Application
Extracts line items from bills/invoices using GPT-4 Vision
"""
import os
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from models import ExtractBillRequest, ExtractBillResponse, ExtractionData, TokenUsage
from extractor import BillExtractor

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global extractor instance
extractor: Optional[BillExtractor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler"""
    global extractor
    
    # Startup
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY not set. API will fail without it.")
    else:
        model = os.getenv("OPENAI_MODEL", "gpt-4o")
        extractor = BillExtractor(api_key=api_key, model=model)
        logger.info(f"Bill Extractor initialized with model: {model}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Bill Extraction API")


# Create FastAPI app
app = FastAPI(
    title="Bill Extraction API",
    description="Extract line items from bills and invoices using AI",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Bill Extraction API",
        "version": "1.0.0"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "ok"}


@app.post("/extract-bill-data", response_model=ExtractBillResponse)
async def extract_bill_data(request: ExtractBillRequest):
    """
    Extract line items from a bill document.
    
    Accepts a document URL (image or PDF) and returns structured bill data
    including:
    - Page-wise line items with item_name, item_amount, item_rate, item_quantity
    - Total item count
    - Token usage for LLM calls
    - Fraud indicators if detected
    
    Example:
    ```
    POST /extract-bill-data
    {
        "document": "https://example.com/bill.png"
    }
    ```
    """
    global extractor
    
    # Validate extractor is initialized
    if extractor is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return ExtractBillResponse(
                is_success=False,
                token_usage=TokenUsage(),
                data=None,
                error_message="OPENAI_API_KEY not configured"
            )
        extractor = BillExtractor(api_key=api_key, model=os.getenv("OPENAI_MODEL", "gpt-4o"))
    
    try:
        logger.info(f"Processing document: {request.document[:100]}...")
        
        # Extract bill data
        extraction_data = await extractor.extract(request.document)
        token_usage = extractor.get_token_usage()
        
        logger.info(
            f"Extraction complete. Items: {extraction_data.total_item_count}, "
            f"Tokens: {token_usage.total_tokens}"
        )
        
        return ExtractBillResponse(
            is_success=True,
            token_usage=token_usage,
            data=extraction_data
        )
        
    except Exception as e:
        logger.error(f"Extraction failed: {str(e)}", exc_info=True)
        
        return ExtractBillResponse(
            is_success=False,
            token_usage=extractor.get_token_usage() if extractor else TokenUsage(),
            data=None,
            error_message=str(e)
        )


# @app.post("/extract-bill-data-v2", response_model=ExtractBillResponse)
# async def extract_bill_data_v2(request: ExtractBillRequest):
#     """
#     Alternative extraction endpoint with enhanced preprocessing.
#     Uses additional image enhancement for difficult documents.
#     """
#     global extractor
    
#     if extractor is None:
#         api_key = os.getenv("OPENAI_API_KEY")
#         if not api_key:
#             return ExtractBillResponse(
#                 is_success=False,
#                 token_usage=TokenUsage(),
#                 data=None,
#                 error_message="OPENAI_API_KEY not configured"
#             )
#         extractor = BillExtractor(api_key=api_key, model=os.getenv("OPENAI_MODEL", "gpt-4o"))
    
#     try:
#         logger.info(f"Processing document (v2): {request.document[:100]}...")
        
#         # Extract with enhanced processing
#         extraction_data = await extractor.extract(request.document)
#         token_usage = extractor.get_token_usage()
        
#         return ExtractBillResponse(
#             is_success=True,
#             token_usage=token_usage,
#             data=extraction_data
#         )
        
#     except Exception as e:
#         logger.error(f"Extraction failed: {str(e)}", exc_info=True)
#         return ExtractBillResponse(
#             is_success=False,
#             token_usage=extractor.get_token_usage() if extractor else TokenUsage(),
#             data=None,
#             error_message=str(e)
#         )


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )

