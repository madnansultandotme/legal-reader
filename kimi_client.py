"""Kimi API client module for OCR and document analysis."""
from openai import OpenAI
from config import Config
import base64

class KimiClient:
    """Client for interacting with Kimi API."""
    
    def __init__(self, api_key):
        """
        Initialize Kimi API client.
        
        Args:
            api_key: Kimi API key
        """
        self.client = OpenAI(
            api_key=api_key,
            base_url=Config.KIMI_API_BASE
        )
        self.model = Config.KIMI_MODEL
    
    def analyze_legal_document(self, image_path, custom_prompt=None):
        """
        Analyze legal document using Kimi vision model.
        
        Args:
            image_path: Path to the document image
            custom_prompt: Optional custom prompt for analysis
            
        Returns:
            Analysis result from Kimi API
        """
        # Encode image to base64
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')
        
        # Determine image format
        image_format = image_path.lower().split('.')[-1]
        if image_format == 'jpg':
            image_format = 'jpeg'
        
        # Default prompt for legal document analysis
        if custom_prompt is None:
            custom_prompt = """Analyze this legal document image and provide:

1. **Document Type**: Identify the type of legal document (e.g., FIR, contract, affidavit, court order, etc.)

2. **Key Information Extraction**:
   - Document number/reference
   - Date and time
   - Parties involved (names, addresses)
   - Case/file numbers
   - Jurisdiction/location

3. **Content Summary**: Provide a clear summary of the document's main content and purpose

4. **Important Sections**: Identify and extract critical sections such as:
   - Allegations/claims
   - Legal provisions cited
   - Signatures and stamps
   - Witness information
   - Any handwritten notes

5. **Document Structure**: Describe the layout and organization of the document

6. **OCR Text**: Extract all readable text from the document

Please format the response in a clear, structured manner."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": custom_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/{image_format};base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ]
            )
            
            return {
                'success': True,
                'content': response.choices[0].message.content,
                'usage': {
                    'prompt_tokens': response.usage.prompt_tokens,
                    'completion_tokens': response.usage.completion_tokens,
                    'total_tokens': response.usage.total_tokens
                }
            }
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def extract_text_only(self, image_path):
        """
        Simple OCR text extraction without analysis.
        
        Args:
            image_path: Path to the document image
            
        Returns:
            Extracted text
        """
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')
        
        image_format = image_path.lower().split('.')[-1]
        if image_format == 'jpg':
            image_format = 'jpeg'
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Extract all text from this image. Provide only the text content without any analysis or formatting."
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/{image_format};base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ]
            )
            
            return {
                'success': True,
                'content': response.choices[0].message.content
            }
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
