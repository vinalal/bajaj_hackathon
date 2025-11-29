"""
Test script for Bill Extraction API
"""
import asyncio
import httpx
import json
import sys


# Test documents (replace with actual URLs)
TEST_DOCUMENTS = [
    # Sample 2 - Pharmacy bill
    "https://hackrx.blob.core.windows.net/assets/datathon-IIT/sample_2.png?sv=2025-07-05&spr=https&st=2025-11-24T14%3A13%3A22Z&se=2026-11-25T14%3A13%3A00Z&sr=b&sp=r&sig=WFJYfNw0PJdZOpOYlsoAW0XujYGG1x2HSbcDREiFXSU%3D",
]


async def test_extract_bill(api_url: str, document_url: str):
    """Test the extract-bill-data endpoint"""
    print(f"\n{'='*60}")
    print(f"Testing document: {document_url[:80]}...")
    print('='*60)
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(
                f"{api_url}/extract-bill-data",
                json={"document": document_url}
            )
            
            print(f"\nStatus Code: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                print(f"\n✅ Success: {data.get('is_success')}")
                
                # Token usage
                token_usage = data.get('token_usage', {})
                print(f"\n📊 Token Usage:")
                print(f"   Total: {token_usage.get('total_tokens', 0)}")
                print(f"   Input: {token_usage.get('input_tokens', 0)}")
                print(f"   Output: {token_usage.get('output_tokens', 0)}")
                
                # Extraction results
                extraction_data = data.get('data', {})
                if extraction_data:
                    print(f"\n📄 Extracted Data:")
                    print(f"   Total Items: {extraction_data.get('total_item_count', 0)}")
                    print(f"   Final Total: {extraction_data.get('final_total', 0)}")
                    
                    # Page-wise items
                    pages = extraction_data.get('pagewise_line_items', [])
                    for page in pages:
                        print(f"\n   Page {page.get('page_no')} ({page.get('page_type')}):")
                        for item in page.get('bill_items', []):
                            print(f"     - {item['item_name']}")
                            print(f"       Amount: {item['item_amount']:.2f}, "
                                  f"Rate: {item['item_rate']:.2f}, "
                                  f"Qty: {item['item_quantity']}")
                    
                    # Fraud indicators
                    fraud = extraction_data.get('fraud_indicators')
                    if fraud:
                        print(f"\n⚠️ Fraud Indicators:")
                        for f in fraud:
                            print(f"     - {f['indicator_type']}: {f['description']} "
                                  f"(confidence: {f['confidence']:.2f})")
                else:
                    print(f"\n❌ Error: {data.get('error_message')}")
                    
            else:
                print(f"\n❌ Error: {response.text}")
                
        except Exception as e:
            print(f"\n❌ Exception: {str(e)}")


async def test_health(api_url: str):
    """Test health endpoint"""
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{api_url}/health")
            print(f"Health check: {response.json()}")
            return response.status_code == 200
        except Exception as e:
            print(f"Health check failed: {e}")
            return False


async def main():
    # API URL
    api_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    
    print(f"\n🚀 Testing Bill Extraction API at: {api_url}")
    
    # Health check
    print("\n📡 Running health check...")
    if not await test_health(api_url):
        print("❌ API is not healthy. Make sure the server is running.")
        return
    
    print("✅ API is healthy!\n")
    
    # Test each document
    for doc_url in TEST_DOCUMENTS:
        await test_extract_bill(api_url, doc_url)
    
    print("\n" + "="*60)
    print("Testing complete!")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())

