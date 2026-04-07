# Legal Document OCR - Kimi API

A modular GUI application for analyzing legal documents using advanced image preprocessing and Kimi AI's vision model.

## Features

- **Advanced Image Preprocessing**
  - Noise reduction using Non-Local Means Denoising
  - Adaptive thresholding for binarization
  - Automatic deskewing/rotation correction
  - Form line and border removal
  - Layout analysis for structured documents

- **Legal Document Analysis**
  - Automatic document type identification
  - Key information extraction (dates, parties, case numbers)
  - Content summarization
  - Critical section identification
  - Full OCR text extraction

- **Modern GUI**
  - Dark mode interface with CustomTkinter
  - Real-time image preview
  - Tabbed interface for different views
  - Export results to text files

## Project Structure

```
legal-document-ocr/
├── ocr_app.py           # Main GUI application
├── config.py            # Configuration and settings
├── image_processor.py   # Image preprocessing module
├── layout_analyzer.py   # Document layout analysis
├── kimi_client.py       # Kimi API client
├── requirements.txt     # Python dependencies
├── .env                 # API key configuration (create from .env.example)
├── .env.example         # Example environment file
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## Installation

1. Clone or download this repository

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Configure your API key (choose one method):

   **Method 1: Using .env file (Recommended)**
   - Copy `.env.example` to `.env`
   - Edit `.env` and replace `your-api-key-here` with your actual API key
   
   **Method 2: Using the GUI**
   - Run the application
   - Enter your API key in the GUI
   - Click "Save API Key"

4. Get your Kimi API key:
   - Visit [platform.moonshot.cn](https://platform.moonshot.cn)
   - Register an account
   - Navigate to API Keys section
   - Create a new API key

## Usage

1. Run the application:
```bash
python ocr_app.py
```

2. Configure API Key:
   - Enter your Kimi API key in the text field
   - Click "Save API Key"

3. Process a Document:
   - Click "Select Document Image"
   - Choose preprocessing options
   - Click "Preprocess Image" (optional but recommended)
   - Select analysis type (Full Analysis or Text Only)
   - Click "Analyze Document"

4. View Results:
   - Switch between tabs to view original, processed images, and results
   - Export results using the "Export Results" button

## Preprocessing Options

- **Noise Reduction**: Removes image noise for clearer text
- **Deskew Image**: Corrects rotation and alignment
- **Remove Lines/Borders**: Removes form lines for better OCR
- **Analyze Layout**: Detects and highlights document regions

## Analysis Types

- **Full Analysis**: Comprehensive legal document analysis including:
  - Document type identification
  - Key information extraction
  - Content summary
  - Important sections
  - Document structure
  - Complete OCR text

- **Text Only**: Simple OCR text extraction without analysis

## Configuration

Edit `config.py` to customize:
- API settings (base URL, model)
- Image processing parameters
- Layout analysis thresholds
- UI dimensions

## Modules

### config.py
Centralized configuration management with API key persistence.

### image_processor.py
Image preprocessing pipeline:
- Noise reduction
- Grayscale conversion
- Adaptive thresholding
- Deskewing
- Line removal
- Base64 encoding for API

### layout_analyzer.py
Document structure detection:
- Contour detection
- Region classification (header, field, narrative, text)
- Visual region highlighting

### kimi_client.py
Kimi API integration:
- Vision model API calls
- Legal document analysis
- Text extraction
- Error handling

### ocr_app.py
Main GUI application with CustomTkinter interface.

## Requirements

- Python 3.8+
- OpenCV for image processing
- CustomTkinter for modern GUI
- Kimi API key

## API Usage

The application uses Kimi K2.5 model which supports:
- Native multimodal architecture
- Vision and text input
- 256K context window
- Advanced reasoning capabilities

## Token Usage

Token consumption is displayed after each analysis:
- Prompt tokens: Input image and text
- Completion tokens: Generated analysis
- Total tokens: Sum of both

## Error Handling

The application includes comprehensive error handling for:
- Invalid API keys
- Image loading failures
- Processing errors
- API communication issues

## Tips for Best Results

1. Use high-quality scans (300 DPI or higher)
2. Ensure good lighting and contrast
3. Apply preprocessing for scanned documents
4. Use layout analysis for structured forms
5. Choose "Full Analysis" for legal documents

## License

This project is provided as-is for educational and commercial use.

## Support

For Kimi API support, visit [platform.moonshot.ai/docs](https://platform.moonshot.ai/docs)

## Credits

- Kimi API by Moonshot AI
- CustomTkinter by Tom Schimansky
- OpenCV for image processing
