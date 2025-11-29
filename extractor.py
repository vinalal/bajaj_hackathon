"""
Bill Extraction Logic using GPT-4 Vision
"""
import base64
import httpx
import json
import re
from typing import Tuple, List, Optional
from io import BytesIO
from PIL import Image
import fitz  # PyMuPDF for PDF handling

from openai import OpenAI
from models import (
    BillItem, PageLineItems, TokenUsage, ExtractionData, 
    FraudIndicator
)
from preprocessor import DocumentPreprocessor, FraudDetector


class BillExtractor:
    """
    Extracts line items from bill documents using GPT-4 Vision.
    Supports images (PNG, JPG, JPEG, WEBP) and PDFs.
    """
    
    def __init__(self, api_key: str, model: str = "gpt-4o"):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.token_usage = TokenUsage()
        self.preprocessor = DocumentPreprocessor()
        self.fraud_detector = FraudDetector()
    
    def _get_extraction_prompt(self) -> str:
        """System prompt for bill extraction"""
        return """You are an expert bill/invoice data extraction system. Your task is to extract ALL line items from the provided bill image with 100% accuracy.

CRITICAL RULES:
1. Extract EVERY line item - do not miss any entries
2. Do NOT double count any items
3. Extract values EXACTLY as shown in the bill
4. For item_amount: Use the NET/TOTAL amount for that line item (after any discounts)
5. For item_rate: Use the unit rate/price per item
6. For item_quantity: Use the quantity/count of items
7. Ignore header rows, subtotals, taxes, and grand totals - only extract individual line items
8. If a column is not visible or not applicable, use reasonable inference based on other values

OUTPUT FORMAT:
Return a valid JSON object with this exact structure:
{
    "page_type": "Bill Detail" | "Final Bill" | "Pharmacy",
    "bill_items": [
        {
            "item_name": "exact name from bill",
            "item_amount": 0.00,
            "item_rate": 0.00,
            "item_quantity": 0.00
        }
    ],
    "subtotal": null or number if explicitly shown,
    "fraud_indicators": [
        {
            "indicator_type": "font_inconsistency" | "whitener_marks" | "overwriting" | "alignment_issues",
            "description": "detailed description",
            "confidence": 0.0-1.0
        }
    ]
}

FRAUD DETECTION:
Look for these anomalies:
- Inconsistent font types/sizes within the same document
- Signs of whitener/correction fluid
- Overwriting or alterations
- Misaligned text or numbers
- Unusual character spacing
- Different ink colors
- Suspicious erasures or modifications

Be thorough and precise. Extract ALL items visible in the image."""

    def _get_multi_page_prompt(self) -> str:
        """Prompt for multi-page document processing"""
        return """You are processing multiple pages of a bill document. For each page:

1. Identify if it's a new page or continuation
2. Extract all line items WITHOUT duplicating items from other pages
3. Assign correct page numbers
4. Identify page type: "Bill Detail", "Final Bill", or "Pharmacy"

Watch for:
- Items that span pages (don't duplicate)
- Running totals vs individual items
- Category subtotals (don't extract as items)

Return JSON with page-wise extraction."""

    async def fetch_document(self, url: str) -> Tuple[bytes, str]:
        """
        Fetch document from URL and determine its type.
        Returns (content_bytes, content_type)
        """
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.get(url)
            response.raise_for_status()
            
            content_type = response.headers.get('content-type', '').lower()
            content = response.content
            
            # Determine file type from content or URL
            if 'pdf' in content_type or url.lower().endswith('.pdf'):
                return content, 'pdf'
            elif any(ext in content_type or url.lower().endswith(ext) 
                    for ext in ['.png', 'png', '.jpg', '.jpeg', 'jpeg', '.webp', 'webp']):
                return content, 'image'
            else:
                # Try to detect from magic bytes
                if content[:4] == b'%PDF':
                    return content, 'pdf'
                return content, 'image'

    def _pdf_to_images(self, pdf_bytes: bytes) -> List[bytes]:
        """Convert PDF pages to images"""
        images = []
        pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
        
        for page_num in range(len(pdf_document)):
            page = pdf_document.load_page(page_num)
            # Higher resolution for better OCR
            mat = fitz.Matrix(2.0, 2.0)
            pix = page.get_pixmap(matrix=mat)
            img_bytes = pix.tobytes("png")
            images.append(img_bytes)
        
        pdf_document.close()
        return images

    def _preprocess_image(self, image_bytes: bytes) -> bytes:
        """
        Preprocess image for better extraction accuracy.
        Uses DocumentPreprocessor for enhanced processing.
        """
        return self.preprocessor.process(image_bytes)
    
    def _detect_fraud(self, image_bytes: bytes) -> list:
        """
        Detect potential fraud indicators in the image.
        """
        return self.fraud_detector.analyze(image_bytes)

    def _encode_image(self, image_bytes: bytes) -> str:
        """Encode image to base64"""
        return base64.b64encode(image_bytes).decode('utf-8')

    def _extract_from_image(self, image_bytes: bytes, page_no: int = 1) -> dict:
        """Extract bill data from a single image using GPT-4 Vision"""
        
        # Preprocess image
        processed_image = self._preprocess_image(image_bytes)
        base64_image = self._encode_image(processed_image)
        
        messages = [
            {
                "role": "system",
                "content": self._get_extraction_prompt()
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Extract all line items from this bill (Page {page_no}). Return ONLY valid JSON, no other text."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ]
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=4096,
            temperature=0.1  # Low temperature for consistency
        )
        
        # Track token usage
        if response.usage:
            self.token_usage.add(
                response.usage.prompt_tokens,
                response.usage.completion_tokens
            )
        
        # Parse response
        content = response.choices[0].message.content
        return self._parse_extraction_response(content, page_no)

    def _parse_extraction_response(self, content: str, page_no: int) -> dict:
        """Parse the LLM response into structured data"""
        try:
            # Try to extract JSON from the response
            # Handle potential markdown code blocks
            json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', content)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Try to find raw JSON
                json_str = content.strip()
                # Remove any leading/trailing non-JSON text
                start_idx = json_str.find('{')
                end_idx = json_str.rfind('}') + 1
                if start_idx != -1 and end_idx > start_idx:
                    json_str = json_str[start_idx:end_idx]
            
            data = json.loads(json_str)
            data['page_no'] = str(page_no)
            return data
            
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            print(f"Raw content: {content}")
            return {
                "page_no": str(page_no),
                "page_type": "Bill Detail",
                "bill_items": [],
                "error": str(e)
            }

    def _validate_and_clean_items(self, items: List[dict]) -> List[BillItem]:
        """Validate and clean extracted items"""
        valid_items = []
        seen_items = set()  # For deduplication
        
        for item in items:
            try:
                # Create unique key for deduplication
                item_key = (
                    item.get('item_name', '').strip().lower(),
                    float(item.get('item_amount', 0)),
                    float(item.get('item_rate', 0)),
                    float(item.get('item_quantity', 0))
                )
                
                if item_key in seen_items:
                    continue  # Skip duplicate
                
                seen_items.add(item_key)
                
                # Validate required fields
                name = item.get('item_name', '').strip()
                if not name:
                    continue
                
                # Parse numeric values
                amount = float(item.get('item_amount', 0))
                rate = float(item.get('item_rate', 0))
                quantity = float(item.get('item_quantity', 0))
                
                # Skip if all values are zero (likely a header or invalid row)
                if amount == 0 and rate == 0 and quantity == 0:
                    continue
                
                # Infer missing values if possible
                if quantity == 0 and rate > 0 and amount > 0:
                    quantity = round(amount / rate, 2)
                elif rate == 0 and quantity > 0 and amount > 0:
                    rate = round(amount / quantity, 2)
                elif amount == 0 and rate > 0 and quantity > 0:
                    amount = round(rate * quantity, 2)
                
                valid_items.append(BillItem(
                    item_name=name,
                    item_amount=amount,
                    item_rate=rate,
                    item_quantity=quantity if quantity > 0 else 1.0
                ))
                
            except (ValueError, TypeError) as e:
                print(f"Item validation error: {e} for item: {item}")
                continue
        
        return valid_items

    async def extract(self, document_url: str) -> ExtractionData:
        """
        Main extraction method.
        Fetches document, processes pages, and returns structured data.
        """
        # Reset token usage for this extraction
        self.token_usage = TokenUsage()
        
        # Fetch document
        content, doc_type = await self.fetch_document(document_url)
        
        # Convert to images if PDF
        if doc_type == 'pdf':
            images = self._pdf_to_images(content)
        else:
            images = [content]
        
        # Process each page
        all_page_items: List[PageLineItems] = []
        all_fraud_indicators: List[FraudIndicator] = []
        subtotals = []
        
        for idx, image_bytes in enumerate(images, start=1):
            # Run image-based fraud detection first
            image_fraud_indicators = self._detect_fraud(image_bytes)
            for fraud in image_fraud_indicators:
                try:
                    all_fraud_indicators.append(FraudIndicator(
                        indicator_type=fraud.get('indicator_type', 'unknown'),
                        description=fraud.get('description', ''),
                        confidence=float(fraud.get('confidence', 0.5)),
                        location=f"Page {idx}"
                    ))
                except Exception:
                    continue
            
            # Extract data using LLM
            page_data = self._extract_from_image(image_bytes, page_no=idx)
            
            # Extract and validate items
            raw_items = page_data.get('bill_items', [])
            valid_items = self._validate_and_clean_items(raw_items)
            
            # Determine page type
            page_type = page_data.get('page_type', 'Bill Detail')
            if page_type not in ['Bill Detail', 'Final Bill', 'Pharmacy']:
                page_type = 'Bill Detail'
            
            page_line_items = PageLineItems(
                page_no=str(idx),
                page_type=page_type,
                bill_items=valid_items
            )
            all_page_items.append(page_line_items)
            
            # Collect subtotals
            if page_data.get('subtotal'):
                subtotals.append({
                    'page_no': str(idx),
                    'subtotal': float(page_data['subtotal'])
                })
            
            # Collect LLM-detected fraud indicators
            if page_data.get('fraud_indicators'):
                for fraud in page_data['fraud_indicators']:
                    try:
                        all_fraud_indicators.append(FraudIndicator(
                            indicator_type=fraud.get('indicator_type', 'unknown'),
                            description=fraud.get('description', ''),
                            confidence=float(fraud.get('confidence', 0.5)),
                            location=f"Page {idx}"
                        ))
                    except Exception:
                        continue
        
        # Calculate totals
        total_item_count = sum(len(page.bill_items) for page in all_page_items)
        final_total = sum(
            item.item_amount 
            for page in all_page_items 
            for item in page.bill_items
        )
        
        return ExtractionData(
            pagewise_line_items=all_page_items,
            total_item_count=total_item_count,
            subtotals=subtotals if subtotals else None,
            final_total=round(final_total, 2),
            fraud_indicators=all_fraud_indicators if all_fraud_indicators else None
        )

    def get_token_usage(self) -> TokenUsage:
        """Return current token usage"""
        return self.token_usage

