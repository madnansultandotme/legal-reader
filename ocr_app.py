"""Main GUI application for Legal Document OCR."""
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
import threading

from config import Config
from image_processor import ImageProcessor
from layout_analyzer import LayoutAnalyzer
from kimi_client import KimiClient
from gpt_client import GPTClient
from logger import logger

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class DocumentOCRApp(ctk.CTk):
    """Main application window for Legal Document OCR."""
    
    def __init__(self):
        super().__init__()
        
        logger.info("="*80)
        logger.info("Legal Document OCR Application Started")
        logger.info("="*80)
        
        self.title("Legal Document OCR - Multi-AI Support")
        self.geometry(f"{Config.WINDOW_WIDTH}x{Config.WINDOW_HEIGHT}")
        
        self.kimi_api_key = Config.load_api_key('KIMI_API_KEY')
        self.openai_api_key = Config.load_api_key('OPENAI_API_KEY')
        self.image_path = None
        self.processed_image = None
        self.current_pil_image = None
        self.zoom_level = 1.0
        self.kimi_client = None
        self.gpt_client = None
        
        self.setup_ui()
        
        # Initialize clients with API keys from .env
        if self.kimi_api_key:
            self.kimi_client = KimiClient(self.kimi_api_key)
            logger.info("Kimi client initialized")
        
        if self.openai_api_key:
            self.gpt_client = GPTClient(self.openai_api_key)
            logger.info("GPT client initialized")
        
        self.update_api_status()
    
    def setup_ui(self):
        """Setup the user interface."""
        # Main container
        main_frame = ctk.CTkFrame(self)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left panel - Controls
        left_panel = ctk.CTkFrame(main_frame, width=350)
        left_panel.pack(side="left", fill="y", padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Theme toggle at the top
        theme_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        theme_frame.pack(pady=(10, 5), padx=10, fill="x")
        
        ctk.CTkLabel(theme_frame, text="Theme:", font=("Arial", 11)).pack(side="left", padx=5)
        
        self.theme_switch = ctk.CTkSwitch(
            theme_frame,
            text="Dark Mode",
            command=self.toggle_theme,
            onvalue="dark",
            offvalue="light"
        )
        self.theme_switch.pack(side="left", padx=5)
        self.theme_switch.select()  # Start with dark mode
        
        # Separator
        ctk.CTkFrame(left_panel, height=2, fg_color="gray").pack(fill="x", pady=10)
        
        # Image selection
        ctk.CTkLabel(left_panel, text="📄 Document Processing", 
                    font=("Arial", 16, "bold")).pack(pady=(10, 10))
        
        select_btn = ctk.CTkButton(left_panel, text="Select Document Image", 
                                   command=self.select_image, width=300)
        select_btn.pack(pady=5)
        
        self.file_label = ctk.CTkLabel(left_panel, text="No file selected", 
                                       font=("Arial", 10), text_color="gray")
        self.file_label.pack(pady=5)
        
        # Processing options
        ctk.CTkLabel(left_panel, text="Preprocessing Options:", 
                    font=("Arial", 12, "bold")).pack(pady=(10, 5))
        
        self.denoise_var = ctk.CTkCheckBox(left_panel, text="Noise Reduction")
        self.denoise_var.pack(pady=3, anchor="w", padx=25)
        self.denoise_var.select()
        
        self.enhance_var = ctk.CTkCheckBox(left_panel, text="Enhance Contrast (CLAHE)")
        self.enhance_var.pack(pady=3, anchor="w", padx=25)
        self.enhance_var.select()
        
        ctk.CTkLabel(left_panel, text="✓ Sharpening (Always Applied)", 
                    font=("Arial", 10), text_color="green").pack(pady=2, anchor="w", padx=25)
        
        ctk.CTkLabel(left_panel, text="✓ Grayscale Conversion (Always Applied)", 
                    font=("Arial", 10), text_color="green").pack(pady=2, anchor="w", padx=25)
        
        self.section_crop_var = ctk.CTkCheckBox(left_panel, text="Section-Based Analysis (Best Accuracy)")
        self.section_crop_var.pack(pady=3, anchor="w", padx=25)
        self.section_crop_var.select()
        
        process_btn = ctk.CTkButton(left_panel, text="Preprocess Image", 
                                    command=self.preprocess_image, width=300)
        process_btn.pack(pady=10)
        
        # AI Model selection
        ctk.CTkLabel(left_panel, text="AI Model:", 
                    font=("Arial", 12, "bold")).pack(pady=(10, 5))
        
        self.ai_model = ctk.CTkSegmentedButton(
            left_panel,
            values=["Kimi K2.5", "GPT-5.4"],
            width=300
        )
        self.ai_model.set("GPT-5.4")
        self.ai_model.pack(pady=5)
        
        # Analysis type
        ctk.CTkLabel(left_panel, text="Analysis Type:", 
                    font=("Arial", 12, "bold")).pack(pady=(10, 5))
        
        self.analysis_type = ctk.CTkSegmentedButton(
            left_panel,
            values=["Full Analysis", "Text Only"],
            width=300
        )
        self.analysis_type.set("Full Analysis")
        self.analysis_type.pack(pady=5)
        
        # OCR button
        self.ocr_btn = ctk.CTkButton(left_panel, text="🔍 Analyze Document", 
                                     command=self.perform_ocr, 
                                     fg_color="green", hover_color="darkgreen",
                                     width=300, height=40, font=("Arial", 14, "bold"))
        self.ocr_btn.pack(pady=15)
        
        # Status label
        self.status_label = ctk.CTkLabel(left_panel, text="Ready", 
                                        font=("Arial", 10), text_color="gray")
        self.status_label.pack(pady=5)
        
        # Right panel - Image display and results
        right_panel = ctk.CTkFrame(main_frame)
        right_panel.pack(side="right", fill="both", expand=True)
        
        # Tabs for different views
        self.tabview = ctk.CTkTabview(right_panel)
        self.tabview.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Image tab
        self.tabview.add("Original Image")
        self.tabview.add("Processed Image")
        self.tabview.add("Cropped Sections")
        self.tabview.add("Analysis Results")
        
        # Original image display with zoom controls
        original_frame = self.tabview.tab("Original Image")
        
        zoom_controls_orig = ctk.CTkFrame(original_frame)
        zoom_controls_orig.pack(pady=5)
        
        ctk.CTkButton(zoom_controls_orig, text="Zoom In", command=lambda: self.zoom_image(1.2, "original"), width=80).pack(side="left", padx=2)
        ctk.CTkButton(zoom_controls_orig, text="Zoom Out", command=lambda: self.zoom_image(0.8, "original"), width=80).pack(side="left", padx=2)
        ctk.CTkButton(zoom_controls_orig, text="Reset", command=lambda: self.reset_zoom("original"), width=80).pack(side="left", padx=2)
        
        self.original_image_label = ctk.CTkLabel(original_frame, text="No image loaded")
        self.original_image_label.pack(expand=True, fill="both")
        
        # Processed image display with zoom controls
        processed_frame = self.tabview.tab("Processed Image")
        
        zoom_controls_proc = ctk.CTkFrame(processed_frame)
        zoom_controls_proc.pack(pady=5)
        
        ctk.CTkButton(zoom_controls_proc, text="Zoom In", command=lambda: self.zoom_image(1.2, "processed"), width=80).pack(side="left", padx=2)
        ctk.CTkButton(zoom_controls_proc, text="Zoom Out", command=lambda: self.zoom_image(0.8, "processed"), width=80).pack(side="left", padx=2)
        ctk.CTkButton(zoom_controls_proc, text="Reset", command=lambda: self.reset_zoom("processed"), width=80).pack(side="left", padx=2)
        
        self.processed_image_label = ctk.CTkLabel(processed_frame, text="No processed image")
        self.processed_image_label.pack(expand=True, fill="both")
        
        # Cropped sections display
        sections_frame = self.tabview.tab("Cropped Sections")
        
        self.sections_container = ctk.CTkScrollableFrame(sections_frame)
        self.sections_container.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.sections_label = ctk.CTkLabel(self.sections_container, text="No sections cropped yet")
        self.sections_label.pack(pady=20)
        
        # Results area
        results_frame = self.tabview.tab("Analysis Results")
        
        # Token usage info
        self.token_label = ctk.CTkLabel(results_frame, text="", 
                                       font=("Arial", 10), text_color="gray")
        self.token_label.pack(pady=5)
        
        self.results_text = ctk.CTkTextbox(results_frame, wrap="word", 
                                          font=("Arial", 12))
        self.results_text.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Export button
        export_btn = ctk.CTkButton(results_frame, text="Export Results", 
                                   command=self.export_results)
        export_btn.pack(pady=5)

    
    def update_api_status(self):
        """Update status based on available API keys."""
        status_parts = []
        if self.kimi_client:
            status_parts.append("✓ Kimi")
        if self.gpt_client:
            status_parts.append("✓ GPT-5.4")
        
        if status_parts:
            self.update_status(f"APIs loaded: {', '.join(status_parts)}")
        else:
            self.update_status("⚠️ No API keys found in .env file")
    
    def zoom_image(self, factor, image_type):
        """Zoom in or out on the image."""
        if image_type == "original" and self.image_path:
            self.zoom_level *= factor
            self.display_original_image()
        elif image_type == "processed" and self.processed_image is not None:
            self.zoom_level *= factor
            self.display_processed_image()
    
    def reset_zoom(self, image_type):
        """Reset zoom to original size."""
        self.zoom_level = 1.0
        if image_type == "original" and self.image_path:
            self.display_original_image()
        elif image_type == "processed" and self.processed_image is not None:
            self.display_processed_image()
    
    def toggle_theme(self):
        """Toggle between light and dark mode."""
        if self.theme_switch.get() == "dark":
            ctk.set_appearance_mode("dark")
            self.theme_switch.configure(text="Dark Mode")
        else:
            ctk.set_appearance_mode("light")
            self.theme_switch.configure(text="Light Mode")
    
    def select_image(self):
        """Open file dialog to select an image."""
        file_path = filedialog.askopenfilename(
            title="Select Document Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.image_path = file_path
            self.file_label.configure(text=os.path.basename(file_path))
            self.display_original_image()
            self.update_status(f"Loaded: {os.path.basename(file_path)}")
    
    def display_original_image(self):
        """Display the original image with current zoom level."""
        if not self.image_path:
            return
        
        try:
            pil_image = Image.open(self.image_path)
            self.current_pil_image = pil_image.copy()
            
            # Apply zoom
            new_size = (int(pil_image.width * self.zoom_level), int(pil_image.height * self.zoom_level))
            pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
            
            # Fit to display area if too large
            max_size = Config.MAX_IMAGE_DISPLAY_SIZE
            if pil_image.width > max_size[0] or pil_image.height > max_size[1]:
                pil_image.thumbnail(max_size, Image.Resampling.LANCZOS)
            
            photo = ctk.CTkImage(
                light_image=pil_image,
                dark_image=pil_image,
                size=pil_image.size
            )
            
            self.original_image_label.configure(image=photo, text="")
            self.original_image_label.image = photo
            
        except Exception as e:
            logger.error(f"Failed to display image: {str(e)}")
            messagebox.showerror("Error", f"Failed to display image: {str(e)}")
    
    def display_processed_image(self):
        """Display the processed image with current zoom level."""
        if self.processed_image is None:
            return
        
        try:
            pil_image = ImageProcessor.cv2_to_pil(self.processed_image)
            
            # Apply zoom
            new_size = (int(pil_image.width * self.zoom_level), int(pil_image.height * self.zoom_level))
            pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
            
            # Fit to display area if too large
            max_size = Config.MAX_IMAGE_DISPLAY_SIZE
            if pil_image.width > max_size[0] or pil_image.height > max_size[1]:
                pil_image.thumbnail(max_size, Image.Resampling.LANCZOS)
            
            photo = ctk.CTkImage(
                light_image=pil_image,
                dark_image=pil_image,
                size=pil_image.size
            )
            
            self.processed_image_label.configure(image=photo, text="")
            self.processed_image_label.image = photo
            
        except Exception as e:
            logger.error(f"Failed to display processed image: {str(e)}")
    
    def display_cropped_sections(self, sections):
        """Display cropped sections in the sections tab."""
        # Clear existing sections
        for widget in self.sections_container.winfo_children():
            widget.destroy()
        
        logger.info(f"Displaying {len(sections)} cropped sections")
        
        section_order = ['header', 'form', 'narrative', 'footer']
        
        for section_name in section_order:
            if section_name in sections and section_name != 'full':
                section_img = sections[section_name]
                
                # Create frame for this section
                section_frame = ctk.CTkFrame(self.sections_container)
                section_frame.pack(fill="x", padx=10, pady=10)
                
                # Section title with dimensions
                height, width = section_img.shape[:2]
                title_text = f"{section_name.upper()} SECTION ({width}x{height}px)"
                title = ctk.CTkLabel(section_frame, text=title_text, 
                                    font=("Arial", 14, "bold"))
                title.pack(pady=5)
                
                # Convert and display section image (keep original resolution, just fit to display)
                pil_section = ImageProcessor.cv2_to_pil(section_img)
                
                # Only resize for display if too large, but keep aspect ratio
                display_max_width = 800
                if pil_section.width > display_max_width:
                    aspect_ratio = pil_section.height / pil_section.width
                    display_height = int(display_max_width * aspect_ratio)
                    display_image = pil_section.resize((display_max_width, display_height), Image.Resampling.LANCZOS)
                else:
                    display_image = pil_section
                
                photo = ctk.CTkImage(
                    light_image=display_image,
                    dark_image=display_image,
                    size=display_image.size
                )
                
                img_label = ctk.CTkLabel(section_frame, image=photo, text="")
                img_label.image = photo
                img_label.pack(pady=5)
                
                # Info label
                info_text = f"Original: {width}x{height}px | Display: {display_image.width}x{display_image.height}px"
                info_label = ctk.CTkLabel(section_frame, text=info_text, 
                                         font=("Arial", 9), text_color="gray")
                info_label.pack(pady=2)
        
        logger.info("Sections displayed successfully")

    
    def preprocess_image(self):
        """Preprocess the selected image."""
        if not self.image_path:
            messagebox.showwarning("Warning", "Please select an image first")
            return
        
        self.update_status("Processing image...")
        self.ocr_btn.configure(state="disabled")
        
        def process():
            try:
                # Get preprocessing options
                denoise = self.denoise_var.get()
                enhance = self.enhance_var.get()
                crop_sections = self.section_crop_var.get()
                
                sections_cropped = False
                
                # Crop sections if requested
                if crop_sections:
                    logger.info("Cropping document into sections...")
                    sections = ImageProcessor.crop_document_sections(self.image_path)
                    self.display_cropped_sections(sections)
                    sections_cropped = True
                    self.update_status(f"Document cropped into {len(sections)-1} sections")
                
                # Process image (simplified - no binarization)
                processed, results = ImageProcessor.preprocess_document(
                    self.image_path,
                    denoise=denoise,
                    enhance=enhance
                )
                
                self.processed_image = processed
                
                # Display processed image
                self.display_processed_image()
                
                # Switch to appropriate tab
                if sections_cropped:
                    self.tabview.set("Cropped Sections")
                    self.update_status("Sections cropped and ready for analysis")
                else:
                    self.tabview.set("Processed Image")
                    self.update_status("Processing complete")
                
            except Exception as e:
                logger.error(f"Processing failed: {str(e)}")
                messagebox.showerror("Error", f"Processing failed: {str(e)}")
                self.update_status("Processing failed")
            finally:
                self.ocr_btn.configure(state="normal")
        
        # Run in thread to avoid blocking UI
        thread = threading.Thread(target=process)
        thread.daemon = True
        thread.start()
    
    def perform_ocr(self):
        """Perform OCR using selected AI model."""
        if not self.image_path:
            messagebox.showwarning("Warning", "Please select an image first")
            return
        
        # Check which AI model is selected
        selected_model = self.ai_model.get()
        
        if selected_model == "Kimi K2.5":
            if not self.kimi_client:
                messagebox.showwarning("Warning", "Kimi API key not configured in .env file")
                return
            client = self.kimi_client
        else:  # GPT-5.4
            if not self.gpt_client:
                messagebox.showwarning("Warning", "OpenAI API key not configured in .env file")
                return
            client = self.gpt_client
        
        # Check if section-based analysis is enabled
        use_sections = self.section_crop_var.get()
        
        # If using sections with GPT-5.4, show verification dialog
        if use_sections and selected_model == "GPT-5.4":
            self.show_verification_dialog(client, selected_model)
        else:
            self.start_analysis(client, selected_model, use_sections)
    
    def show_verification_dialog(self, client, selected_model):
        """Show dialog to verify the image before sending to LLM."""
        from image_processor import ImageProcessor
        
        logger.info("Preparing image for verification...")
        
        # Create verification window
        verify_window = ctk.CTkToplevel(self)
        verify_window.title("Verify Image Before Sending")
        verify_window.geometry("900x700")
        verify_window.grab_set()  # Make it modal
        
        # Title
        title_label = ctk.CTkLabel(
            verify_window, 
            text="📋 Verify Image Before Sending to AI",
            font=("Arial", 18, "bold")
        )
        title_label.pack(pady=10)
        
        # Info label
        info_label = ctk.CTkLabel(
            verify_window,
            text="This is the merged image that will be sent to the AI model.\nPlease verify it looks correct before proceeding.",
            font=("Arial", 12)
        )
        info_label.pack(pady=5)
        
        # Crop and merge sections
        try:
            sections = ImageProcessor.crop_document_sections(self.image_path)
            merged_path = ImageProcessor.merge_sections_into_image(sections)
            
            if not merged_path:
                messagebox.showerror("Error", "Failed to merge sections")
                verify_window.destroy()
                return
            
            # Display merged image
            image_frame = ctk.CTkFrame(verify_window)
            image_frame.pack(fill="both", expand=True, padx=20, pady=10)
            
            # Load and display image
            pil_image = Image.open(merged_path)
            
            # Resize for display
            display_width = 850
            aspect_ratio = pil_image.height / pil_image.width
            display_height = int(display_width * aspect_ratio)
            
            if display_height > 500:
                display_height = 500
                display_width = int(display_height / aspect_ratio)
            
            pil_image = pil_image.resize((display_width, display_height), Image.Resampling.LANCZOS)
            
            photo = ctk.CTkImage(
                light_image=pil_image,
                dark_image=pil_image,
                size=(display_width, display_height)
            )
            
            img_label = ctk.CTkLabel(image_frame, image=photo, text="")
            img_label.image = photo
            img_label.pack(pady=10)
            
            # Image info
            info_text = f"Image Size: {pil_image.width}x{pil_image.height} | Path: {merged_path}"
            path_label = ctk.CTkLabel(verify_window, text=info_text, font=("Arial", 10), text_color="gray")
            path_label.pack(pady=5)
            
            # Buttons frame
            button_frame = ctk.CTkFrame(verify_window)
            button_frame.pack(pady=15)
            
            def on_confirm():
                logger.info("User confirmed image verification")
                verify_window.destroy()
                self.start_analysis(client, selected_model, True, merged_path)
            
            def on_cancel():
                logger.info("User cancelled image verification")
                verify_window.destroy()
            
            # Confirm button
            confirm_btn = ctk.CTkButton(
                button_frame,
                text="✓ Confirm & Send to AI",
                command=on_confirm,
                fg_color="green",
                hover_color="darkgreen",
                width=200,
                height=40,
                font=("Arial", 14, "bold")
            )
            confirm_btn.pack(side="left", padx=10)
            
            # Cancel button
            cancel_btn = ctk.CTkButton(
                button_frame,
                text="✗ Cancel",
                command=on_cancel,
                fg_color="red",
                hover_color="darkred",
                width=150,
                height=40,
                font=("Arial", 14, "bold")
            )
            cancel_btn.pack(side="left", padx=10)
            
        except Exception as e:
            logger.error(f"Verification failed: {str(e)}")
            messagebox.showerror("Error", f"Failed to prepare image: {str(e)}")
            verify_window.destroy()
    
    def start_analysis(self, client, selected_model, use_sections, merged_path=None):
        """Start the actual analysis after verification."""
        self.update_status(f"Analyzing document with {selected_model}...")
        self.ocr_btn.configure(state="disabled")
        self.results_text.delete("1.0", "end")
        self.results_text.insert("1.0", f"Processing with {selected_model}... Please wait...")
        
        def analyze():
            try:
                # Get section-based analysis option
                logger.info(f"Starting analysis with {selected_model}, section-based: {use_sections}")
                
                # Choose analysis type
                if self.analysis_type.get() == "Full Analysis":
                    if hasattr(client, 'analyze_legal_document'):
                        # GPT client supports section-based analysis
                        if selected_model == "GPT-5.4" and use_sections and merged_path:
                            # Use the pre-merged image
                            result = client._analyze_full_image(merged_path, None)
                        elif selected_model == "GPT-5.4":
                            result = client.analyze_legal_document(self.image_path, use_sections=use_sections)
                        else:
                            result = client.analyze_legal_document(self.image_path)
                    else:
                        result = client.analyze_legal_document(self.image_path)
                else:
                    result = client.extract_text_only(self.image_path)
                
                if result['success']:
                    self.results_text.delete("1.0", "end")
                    self.results_text.insert("1.0", result['content'])
                    
                    # Display token usage if available
                    if 'usage' in result:
                        usage = result['usage']
                        token_info = (f"Model: {selected_model} | "
                                    f"Tokens - Prompt: {usage['prompt_tokens']}, "
                                    f"Completion: {usage['completion_tokens']}, "
                                    f"Total: {usage['total_tokens']}")
                        self.token_label.configure(text=token_info)
                    
                    self.update_status(f"Analysis complete ({selected_model})")
                    self.tabview.set("Analysis Results")
                else:
                    self.results_text.delete("1.0", "end")
                    self.results_text.insert("1.0", f"Error: {result['error']}")
                    self.update_status("Analysis failed")
                    messagebox.showerror("Error", f"API Error: {result['error']}")
                
            except Exception as e:
                self.results_text.delete("1.0", "end")
                self.results_text.insert("1.0", f"Error: {str(e)}")
                self.update_status("Analysis failed")
                messagebox.showerror("Error", f"Analysis failed: {str(e)}")
            finally:
                self.ocr_btn.configure(state="normal")
        
        # Run in thread
        thread = threading.Thread(target=analyze)
        thread.daemon = True
        thread.start()
    
    def export_results(self):
        """Export analysis results to a text file."""
        content = self.results_text.get("1.0", "end").strip()
        if not content or content == "No results yet":
            messagebox.showwarning("Warning", "No results to export")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Save Results",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                messagebox.showinfo("Success", "Results exported successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Export failed: {str(e)}")
    
    def update_status(self, message):
        """Update status label."""
        self.status_label.configure(text=message)


def main():
    """Main entry point."""
    app = DocumentOCRApp()
    app.mainloop()


if __name__ == "__main__":
    main()
