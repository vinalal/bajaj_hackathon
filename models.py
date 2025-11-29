"""
Pydantic models for Bill Extraction API
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from enum import Enum


class PageType(str, Enum):
    BILL_DETAIL = "Bill Detail"
    FINAL_BILL = "Final Bill"
    PHARMACY = "Pharmacy"


class BillItem(BaseModel):
    """Individual line item from a bill"""
    item_name: str = Field(..., description="Exactly as mentioned in the bill")
    item_amount: float = Field(..., description="Net Amount of the item post discounts")
    item_rate: float = Field(..., description="Exactly as mentioned in the bill")
    item_quantity: float = Field(..., description="Exactly as mentioned in the bill")


class PageLineItems(BaseModel):
    """Line items for a single page"""
    page_no: str = Field(..., description="Page number as string")
    page_type: Literal["Bill Detail", "Final Bill", "Pharmacy"] = Field(
        ..., description="Type of the bill page"
    )
    bill_items: List[BillItem] = Field(default_factory=list)


class TokenUsage(BaseModel):
    """Token usage tracking for LLM calls"""
    total_tokens: int = Field(default=0)
    input_tokens: int = Field(default=0)
    output_tokens: int = Field(default=0)
    
    def add(self, input_tokens: int, output_tokens: int):
        """Add token counts from an LLM call"""
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens = self.input_tokens + self.output_tokens


class FraudIndicator(BaseModel):
    """Detected fraud indicators in the document"""
    indicator_type: str = Field(..., description="Type of fraud indicator")
    description: str = Field(..., description="Description of the anomaly")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    location: Optional[str] = Field(None, description="Location in document if applicable")


class ExtractionData(BaseModel):
    """Extracted bill data"""
    pagewise_line_items: List[PageLineItems] = Field(default_factory=list)
    total_item_count: int = Field(default=0)
    subtotals: Optional[List[dict]] = Field(None, description="Subtotals if present in bill")
    final_total: Optional[float] = Field(None, description="Final total of all items")
    fraud_indicators: Optional[List[FraudIndicator]] = Field(
        None, description="Detected fraud indicators"
    )


class ExtractBillResponse(BaseModel):
    """API Response model"""
    is_success: bool = Field(...)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    data: Optional[ExtractionData] = Field(None)
    error_message: Optional[str] = Field(None)


class ExtractBillRequest(BaseModel):
    """API Request model"""
    document: str = Field(..., description="URL of the document to process")

