"""Image preprocessing module for document OCR."""
import cv2
import numpy as np
from PIL import Image
from config import Config
from logger import logger

class ImageProcessor:
    """Handles all image preprocessing operations."""
    
    @staticmethod
    def crop_document_sections(image_path):
        """
        Crop document into sections for better OCR.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Dictionary with cropped sections
        """
        logger.info(f"Cropping document sections from: {image_path}")
        
        img = cv2.imread(image_path)
        if img is None:
            logger.error(f"Failed to load image: {image_path}")
            raise ValueError("Failed to load image")
        
        # Convert to RGB for display
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width = img_rgb.shape[:2]
        
        logger.debug(f"Image dimensions: {width}x{height}")
        
        # Crop different sections
        sections = {}
        
        # Top header section (0-15% of height)
        header_section = img_rgb[0:int(height*0.15), 0:width]
        sections['header'] = header_section
        logger.debug(f"Header section: {header_section.shape}")
        
        # Table/form section (15-45% of height)
        form_section = img_rgb[int(height*0.15):int(height*0.45), 0:width]
        sections['form'] = form_section
        logger.debug(f"Form section: {form_section.shape}")
        
        # Narrative section (45-85% of height)
        narrative_section = img_rgb[int(height*0.45):int(height*0.85), 0:width]
        sections['narrative'] = narrative_section
        logger.debug(f"Narrative section: {narrative_section.shape}")
        
        # Footer section (85-100% of height)
        footer_section = img_rgb[int(height*0.85):height, 0:width]
        sections['footer'] = footer_section
        logger.debug(f"Footer section: {footer_section.shape}")
        
        # Full image
        sections['full'] = img_rgb
        
        logger.info(f"Successfully cropped {len(sections)} sections")
        return sections
    
    @staticmethod
    def save_section_as_temp(section, section_name):
        """
        Save a section as temporary image file.
        
        Args:
            section: Image section (numpy array)
            section_name: Name of the section
            
        Returns:
            Path to saved temporary file
        """
        import os
        
        # Create temp directory if it doesn't exist
        temp_dir = "temp_sections"
        if not os.path.exists(temp_dir):
            os.makedirs(temp_dir)
        
        # Save section as image file
        temp_path = os.path.join(temp_dir, f"{section_name}.jpg")
        
        # Convert RGB to BGR for OpenCV
        if len(section.shape) == 3:
            section_bgr = cv2.cvtColor(section, cv2.COLOR_RGB2BGR)
        else:
            section_bgr = section
        
        cv2.imwrite(temp_path, section_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        logger.debug(f"Saved section '{section_name}' to: {temp_path}")
        return temp_path
    
    @staticmethod
    def merge_sections_into_image(sections):
        """
        Merge cropped sections back into a single high-resolution image.
        
        Args:
            sections: Dictionary of section images
            
        Returns:
            Path to merged image file
        """
        import os
        
        logger.info("Merging sections into single high-resolution image...")
        
        section_order = ['header', 'form', 'narrative', 'footer']
        section_images = []
        
        # Collect sections in order (keep original resolution)
        for section_name in section_order:
            if section_name in sections:
                section_img = sections[section_name]
                section_images.append(section_img)
                logger.debug(f"{section_name} section: {section_img.shape}")
        
        if not section_images:
            logger.error("No sections to merge")
            return None
        
        # Stack sections vertically (maintains full resolution)
        merged_image = np.vstack(section_images)
        
        logger.info(f"Merged image shape: {merged_image.shape} (full resolution maintained)")
        
        # Create temp directory if it doesn't exist
        temp_dir = "temp_sections"
        if not os.path.exists(temp_dir):
            os.makedirs(temp_dir)
        
        # Save merged image at high quality
        merged_path = os.path.join(temp_dir, "merged_document.jpg")
        
        # Convert RGB to BGR for OpenCV
        if len(merged_image.shape) == 3:
            merged_bgr = cv2.cvtColor(merged_image, cv2.COLOR_RGB2BGR)
        else:
            merged_bgr = merged_image
        
        # Save with maximum quality
        cv2.imwrite(merged_path, merged_bgr, [cv2.IMWRITE_JPEG_QUALITY, 100])
        
        # Get file size
        file_size = os.path.getsize(merged_path) / (1024 * 1024)  # MB
        logger.info(f"Merged image saved to: {merged_path} ({file_size:.2f} MB)")
        
        return merged_path
    
    @staticmethod
    def preprocess_section(section_image):
        """
        Preprocess a cropped section (already in numpy array format).
        
        Args:
            section_image: Section image as numpy array (RGB)
            
        Returns:
            Preprocessed section image
        """
        logger.debug("Preprocessing section...")
        
        # Convert RGB to BGR for OpenCV processing
        if len(section_image.shape) == 3:
            img = cv2.cvtColor(section_image, cv2.COLOR_RGB2BGR)
        else:
            img = section_image
        
        # Apply noise reduction
        img = ImageProcessor._denoise_image(img)
        
        # Apply sharpening
        img = ImageProcessor._sharpen_image(img)
        
        # Convert to grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        logger.debug("Section preprocessing complete")
        return enhanced
    
    @staticmethod
    def preprocess_document(image_path, denoise=True, deskew=False, remove_lines=False, enhance=False):
        """
        Simplified preprocessing pipeline - noise removal, sharpening, and grayscale.
        
        Args:
            image_path: Path to the input image
            denoise: Apply noise reduction
            deskew: Correct image rotation (disabled by default)
            remove_lines: Remove horizontal/vertical lines (disabled by default)
            enhance: Apply additional enhancement for better OCR
            
        Returns:
            Tuple of (processed_image, intermediate_results)
        """
        logger.info(f"Starting preprocessing for: {image_path}")
        logger.debug(f"Options - denoise:{denoise}, enhance:{enhance}")
        
        img = cv2.imread(image_path)
        if img is None:
            logger.error(f"Failed to load image: {image_path}")
            raise ValueError("Failed to load image")
        
        results = {'original': img.copy()}
        logger.debug(f"Original image shape: {img.shape}")
        
        # Step 1: Resize if image is too large (for better processing)
        height, width = img.shape[:2]
        max_dimension = 3000
        if max(height, width) > max_dimension:
            scale = max_dimension / max(height, width)
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            results['resized'] = img.copy()
            logger.info(f"Resized image from {width}x{height} to {img.shape[1]}x{img.shape[0]}")
        
        # Step 2: Noise reduction (keeps color)
        if denoise:
            logger.debug("Applying noise reduction...")
            img = ImageProcessor._denoise_image(img)
            results['denoised'] = img.copy()
        
        # Step 3: Sharpen image to remove blurriness
        logger.debug("Applying sharpening filter...")
        img = ImageProcessor._sharpen_image(img)
        results['sharpened'] = img.copy()
        
        # Step 4: Convert to grayscale
        logger.debug("Converting to grayscale...")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        results['grayscale'] = gray.copy()
        
        # Step 5: Enhance contrast using CLAHE
        if enhance:
            logger.debug("Applying CLAHE enhancement...")
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            results['enhanced'] = gray.copy()
        
        logger.info("Preprocessing completed successfully")
        return gray, results
    
    @staticmethod
    def _sharpen_image(img):
        """Apply sharpening filter to remove blurriness."""
        # Create sharpening kernel
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])
        
        # Apply the kernel
        sharpened = cv2.filter2D(img, -1, kernel)
        return sharpened
    
    @staticmethod
    def _denoise_image(img):
        """Apply noise reduction to the image."""
        return cv2.fastNlMeansDenoisingColored(
            img, None,
            Config.DENOISE_H,
            Config.DENOISE_H_COLOR,
            Config.DENOISE_TEMPLATE_WINDOW_SIZE,
            Config.DENOISE_SEARCH_WINDOW_SIZE
        )
    
    @staticmethod
    def _deskew_image(binary):
        """Correct image rotation/skew."""
        coords = np.column_stack(np.where(binary > 0))
        angle = cv2.minAreaRect(coords)[-1]
        
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        
        (h, w) = binary.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        return cv2.warpAffine(
            binary, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
    
    @staticmethod
    def _remove_lines(binary):
        """Remove horizontal and vertical lines from forms."""
        horizontal_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            Config.LINE_REMOVAL_HORIZONTAL_KERNEL
        )
        vertical_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            Config.LINE_REMOVAL_VERTICAL_KERNEL
        )
        
        # Detect lines
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
        
        # Remove lines
        no_lines = cv2.subtract(binary, horizontal_lines)
        no_lines = cv2.subtract(no_lines, vertical_lines)
        
        return no_lines
    
    @staticmethod
    def image_to_base64(image_path):
        """Convert image to base64 string for API transmission."""
        import base64
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    
    @staticmethod
    def cv2_to_pil(cv2_image):
        """Convert OpenCV image to PIL Image."""
        if len(cv2_image.shape) == 2:  # Grayscale
            return Image.fromarray(cv2_image)
        else:  # Color
            return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))
    
    @staticmethod
    def resize_for_display(pil_image, max_size):
        """Resize image for display while maintaining aspect ratio."""
        pil_image.thumbnail(max_size, Image.Resampling.LANCZOS)
        return pil_image
