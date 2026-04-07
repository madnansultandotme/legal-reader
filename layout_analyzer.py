"""Layout analysis module for structured document detection."""
import cv2
from config import Config

class LayoutAnalyzer:
    """Analyzes document layout and identifies form structures."""
    
    @staticmethod
    def analyze_layout(image):
        """
        Detect table structures and text regions in the document.
        
        Args:
            image: Binary image (preprocessed)
            
        Returns:
            List of detected regions with their properties
        """
        contours, _ = cv2.findContours(
            image,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        regions = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            
            # Filter by size (form fields typically have specific dimensions)
            if (Config.MIN_REGION_AREA < area < Config.MAX_REGION_AREA and
                w > Config.MIN_REGION_WIDTH and h > Config.MIN_REGION_HEIGHT):
                
                region_type = LayoutAnalyzer._classify_region(w, h)
                regions.append({
                    'x': x,
                    'y': y,
                    'width': w,
                    'height': h,
                    'area': area,
                    'type': region_type
                })
        
        return regions
    
    @staticmethod
    def _classify_region(width, height):
        """
        Classify region type based on dimensions.
        
        Args:
            width: Region width
            height: Region height
            
        Returns:
            Region type string
        """
        aspect_ratio = width / height if height > 0 else 0
        
        if aspect_ratio > 10:  # Very wide = horizontal line/header
            return 'header'
        elif aspect_ratio > 3:  # Wide rectangle = form field
            return 'field'
        elif height > 200:  # Tall = narrative text block
            return 'narrative'
        else:
            return 'text'
    
    @staticmethod
    def draw_regions(image, regions):
        """
        Draw detected regions on the image for visualization.
        
        Args:
            image: Input image
            regions: List of detected regions
            
        Returns:
            Image with drawn regions
        """
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image.copy()
        
        colors = {
            'header': (255, 0, 0),      # Blue
            'field': (0, 255, 0),       # Green
            'narrative': (0, 0, 255),   # Red
            'text': (255, 255, 0)       # Cyan
        }
        
        for region in regions:
            color = colors.get(region['type'], (255, 255, 255))
            cv2.rectangle(
                output,
                (region['x'], region['y']),
                (region['x'] + region['width'], region['y'] + region['height']),
                color,
                2
            )
            
            # Add label
            label = region['type']
            cv2.putText(
                output,
                label,
                (region['x'], region['y'] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )
        
        return output
