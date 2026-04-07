"""Configuration module for the Legal Document OCR application."""
import os
import json
from pathlib import Path

class Config:
    """Application configuration handler."""
    
    CONFIG_FILE = "config.json"
    
    # Kimi API settings
    KIMI_API_BASE = "https://api.moonshot.ai/v1"
    KIMI_MODEL = "kimi-k2.5"
    
    # OpenAI API settings
    OPENAI_API_BASE = "https://api.openai.com/v1"
    OPENAI_MODEL = "gpt-4o"  # Latest GPT-4 model with vision
    
    # Image processing parameters - Enhanced for better OCR
    DENOISE_H = 15  # Increased for better noise reduction
    DENOISE_H_COLOR = 15
    DENOISE_TEMPLATE_WINDOW_SIZE = 7
    DENOISE_SEARCH_WINDOW_SIZE = 21
    
    # Adaptive threshold parameters
    ADAPTIVE_THRESH_BLOCK_SIZE = 15  # Increased for better text detection
    ADAPTIVE_THRESH_C = 3
    
    # Morphological operations for better text clarity
    MORPH_KERNEL_SIZE = (2, 2)  # For text enhancement
    
    LINE_REMOVAL_HORIZONTAL_KERNEL = (40, 1)
    LINE_REMOVAL_VERTICAL_KERNEL = (1, 40)
    
    # Layout analysis parameters
    MIN_REGION_AREA = 1000
    MAX_REGION_AREA = 50000
    MIN_REGION_WIDTH = 50
    MIN_REGION_HEIGHT = 20
    
    # UI settings
    WINDOW_WIDTH = 1400
    WINDOW_HEIGHT = 900
    MAX_IMAGE_DISPLAY_SIZE = (600, 600)
    
    @staticmethod
    def save_api_key(api_key):
        """Save API key to config file."""
        config_data = {}
        if os.path.exists(Config.CONFIG_FILE):
            with open(Config.CONFIG_FILE, 'r') as f:
                config_data = json.load(f)
        
        config_data['api_key'] = api_key
        
        with open(Config.CONFIG_FILE, 'w') as f:
            json.dump(config_data, f)
    
    @staticmethod
    def load_api_key(key_name='KIMI_API_KEY'):
        """Load API key from .env file or config.json."""
        # First try to load from .env file
        env_path = Path('.env')
        if env_path.exists():
            with open(env_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        if key.strip() == key_name:
                            api_key = value.strip()
                            if api_key and api_key != 'your-openai-api-key-here' and api_key != 'your-api-key-here':
                                return api_key
        
        # Fallback to config.json
        if os.path.exists(Config.CONFIG_FILE):
            with open(Config.CONFIG_FILE, 'r') as f:
                config_data = json.load(f)
                return config_data.get('api_key', '')
        return ''
