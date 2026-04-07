"""GPT-5.4 API client module for OCR and document analysis."""
from openai import OpenAI
from config import Config
from logger import logger
import base64

class GPTClient:
    """Client for interacting with OpenAI GPT-5.4 API."""
    
    def __init__(self, api_key):
        """
        Initialize GPT-5.4 API client.
        
        Args:
            api_key: OpenAI API key
        """
        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-5.4"
        logger.info("GPT-5.4 client initialized")
    
    def analyze_legal_document(self, image_path, custom_prompt=None, use_sections=True):
        """
        Analyze legal document using GPT-5.4 with reasoning.
        
        Args:
            image_path: Path to the document image
            custom_prompt: Optional custom prompt for analysis
            use_sections: Whether to crop and analyze sections separately
            
        Returns:
            Analysis result from GPT API
        """
        logger.info(f"Starting GPT-5.4 analysis for: {image_path}")
        logger.debug(f"Use sections: {use_sections}")
        
        try:
            if use_sections:
                return self._analyze_with_sections(image_path, custom_prompt)
            else:
                return self._analyze_full_image(image_path, custom_prompt)
        
        except Exception as e:
            logger.error(f"GPT-5.4 analysis failed: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _analyze_with_sections(self, image_path, custom_prompt):
        """Analyze document by cropping into sections and merging back."""
        from image_processor import ImageProcessor
        
        logger.info("Cropping document into sections...")
        sections = ImageProcessor.crop_document_sections(image_path)
        
        # Merge sections back into one image
        logger.info("Merging sections back into single image...")
        merged_image_path = ImageProcessor.merge_sections_into_image(sections)
        
        if not merged_image_path:
            logger.warning("Failed to merge sections, using original image")
            return self._analyze_full_image(image_path, custom_prompt)
        
        logger.info(f"Analyzing merged image with GPT-5.4...")
        
        # Analyze the merged image
        result = self._analyze_full_image(merged_image_path, custom_prompt)
        
        logger.info("Section-based analysis completed")
        return result
    
    def _combine_section_results(self, section_results):
        """Combine results from different sections (deprecated - now using merged image)."""
        combined = "# LEGAL DOCUMENT ANALYSIS\n\n"
        
        section_order = ['header', 'form', 'narrative', 'footer']
        
        for section_name in section_order:
            if section_name in section_results:
                combined += f"## {section_name.upper()} SECTION\n\n"
                combined += section_results[section_name]
                combined += "\n\n" + "="*80 + "\n\n"
        
        return combined
    
    def _analyze_full_image(self, image_path, custom_prompt):
        """Analyze full image without sectioning."""
        # Encode image to base64
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')
        
        # Determine image format
        image_format = image_path.lower().split('.')[-1]
        if image_format == 'jpg':
            image_format = 'jpeg'
        
        # Default prompt for legal document analysis
        if custom_prompt is None:
            custom_prompt = """Analyze this legal document image in detail and provide:

1. **Document Type**: Identify the exact type of legal document
2. **Key Information**: Extract document numbers, dates, parties, case numbers, jurisdiction
3. **Content Summary**: Comprehensive summary of main content and legal significance
4. **Important Sections**: Allegations, legal provisions, signatures, stamps, witness info
5. **Document Structure**: Layout and organization
6. **Complete OCR Text**: Extract ALL readable text maintaining original structure

Format the response clearly with proper headings."""
        
        logger.debug(f"Sending request to GPT-5.4 API...")
        
        # Build input using Responses API format
        response = self.client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": custom_prompt
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/{image_format};base64,{image_base64}"
                        }
                    ]
                }
            ],
            text={
                "verbosity": "high"
            },
            reasoning={
                "effort": "medium"
            }
        )
        
        logger.debug("Received response from GPT-5.4")
        
        # Extract the output text
        content = ""
        if hasattr(response, 'output_text'):
            content = response.output_text
        elif hasattr(response, 'output'):
            # Parse output array
            for item in response.output:
                if isinstance(item, dict) and item.get("role") == "assistant":
                    for content_item in item.get("content", []):
                        if isinstance(content_item, dict):
                            # Try both 'text' and 'output_text' types
                            if content_item.get("type") in ["text", "output_text"]:
                                content += content_item.get("text", "")
        
        # Get usage info if available
        usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0
        }
        
        if hasattr(response, 'usage'):
            usage = {
                'prompt_tokens': getattr(response.usage, 'prompt_tokens', 0),
                'completion_tokens': getattr(response.usage, 'completion_tokens', 0),
                'total_tokens': getattr(response.usage, 'total_tokens', 0)
            }
            logger.info(f"Token usage - Total: {usage['total_tokens']}")
        
        return {
            'success': True,
            'content': content,
            'usage': usage
        }
    
    def extract_text_only(self, image_path):
        """
        Simple OCR text extraction without analysis.
        
        Args:
            image_path: Path to the document image
            
        Returns:
            Extracted text
        """
        logger.info(f"Extracting text from: {image_path}")
        
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')
        
        image_format = image_path.lower().split('.')[-1]
        if image_format == 'jpg':
            image_format = 'jpeg'
        
        try:
            response = self.client.responses.create(
                model=self.model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": "Extract ALL text from this image exactly as it appears. Maintain the original structure, formatting, and layout."
                            },
                            {
                                "type": "input_image",
                                "image_url": f"data:image/{image_format};base64,{image_base64}"
                            }
                        ]
                    }
                ],
                text={
                    "verbosity": "high"
                },
                reasoning={
                    "effort": "low"
                }
            )
            
            # Extract the output text
            content = ""
            if hasattr(response, 'output_text'):
                content = response.output_text
            elif hasattr(response, 'output'):
                for item in response.output:
                    if isinstance(item, dict) and item.get("role") == "assistant":
                        for content_item in item.get("content", []):
                            if isinstance(content_item, dict):
                                if content_item.get("type") in ["text", "output_text"]:
                                    content += content_item.get("text", "")
            
            logger.info("Text extraction completed")
            return {
                'success': True,
                'content': content
            }
        
        except Exception as e:
            logger.error(f"Text extraction failed: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
