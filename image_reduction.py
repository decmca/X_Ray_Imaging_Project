"""
Grand X-Ray Slam Image Resizer for Local Processing
Resize all X-ray images from Division A and B to create a smaller, standardized dataset
Processes images from local LaCie drive at /Volumes/LaCie/grand_xray_slam

Features:
- Processes X-ray images as grayscale (single channel) for optimal medical imaging
- Resizes to 384x384 with high-quality LANCZOS resampling
- Maintains aspect ratio by cropping (better than padding for medical images)
- Significant space savings from both resizing and grayscale conversion
- Resume capability for interrupted processing
- Multiprocessing support for faster processing
- Comprehensive logging and error handling
- Configuration validation and memory monitoring

Required dependencies:
pip install Pillow tqdm pandas psutil
"""

import os
import glob
import shutil
import json
import logging
import multiprocessing as mp
import random
from datetime import datetime
from functools import partial
from PIL import Image, ImageOps
from tqdm.auto import tqdm
import pandas as pd

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("⚠️  psutil not available - memory monitoring disabled. Install with: pip install psutil")

# --- CONFIGURATION ---

# Source folders from local LaCie drive
source_folders = [
    #'/Volumes/LaCie/grand_xray_slam/train1',
    '/Volumes/LaCie/grand_xray_slam/train2', 
    #'/Volumes/LaCie/grand_xray_slam/test1',
    '/Volumes/LaCie/grand_xray_slam/test2'
]

# CSV files to copy over
csv_files = [
    '/Volumes/LaCie/grand_xray_slam/train1.csv',
    '/Volumes/LaCie/grand_xray_slam/train2.csv',
    '/Volumes/LaCie/grand_xray_slam/sample_submission_1.csv',
    '/Volumes/LaCie/grand_xray_slam/sample_submission_2.csv'
]

# Output base folder - Local directory (you can change this path as needed)
# Options:
# - Same drive: '/Volumes/LaCie/grand_xray_resized_384'
# - Home directory: os.path.expanduser('~/grand_xray_resized_384')
# - Desktop: os.path.expanduser('~/Desktop/grand_xray_resized_384')
# - Different drive: '/Volumes/YourOtherDrive/grand_xray_resized_384'
output_base_folder = '/Users/declanmcalinden1/PycharmProjects/Kaggle_Test/Grand_X_Ray_Slam/data'

# Image processing settings
TARGET_SIZE = (384, 384)
JPEG_QUALITY = 95  # High quality for medical images (grayscale X-rays)

# --- HELPER FUNCTIONS ---

def validate_configuration():
    """Validate configuration before processing"""
    errors = []
    warnings = []
    
    # Check source folders
    for folder in source_folders:
        if not os.path.exists(folder):
            errors.append(f"Source folder not found: {folder}")
        elif not os.access(folder, os.R_OK):
            errors.append(f"Source folder not readable: {folder}")
    
    # Check output directory permissions
    output_parent = os.path.dirname(output_base_folder)
    if not os.path.exists(output_parent):
        errors.append(f"Output parent directory not found: {output_parent}")
    elif not os.access(output_parent, os.W_OK):
        errors.append(f"Output directory not writable: {output_parent}")
    
    # Check disk space
    try:
        if PSUTIL_AVAILABLE:
            disk_usage = psutil.disk_usage(output_parent)
            free_gb = disk_usage.free / (1024**3)
        else:
            _, _, free_bytes = shutil.disk_usage(output_parent)
            free_gb = free_bytes / (1024**3)
        
        if free_gb < 10:  # Less than 10GB free
            warnings.append(f"Low disk space: {free_gb:.1f} GB available")
    except Exception as e:
        warnings.append(f"Could not check available disk space: {e}")
    
    # Check CSV files
    missing_csvs = [csv for csv in csv_files if not os.path.exists(csv)]
    if missing_csvs:
        warnings.extend([f"CSV file not found: {csv}" for csv in missing_csvs])
    
    return errors, warnings

def setup_logging(output_base):
    """Setup logging to both console and file"""
    log_filename = f"image_processing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_path = os.path.join(output_base, log_filename)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_base, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {log_path}")
    return logger

def check_memory_usage():
    """Check current memory usage"""
    if not PSUTIL_AVAILABLE:
        return True, "Memory monitoring not available"
    
    try:
        memory = psutil.virtual_memory()
        if memory.percent > 85:  # More than 85% memory used
            return False, f"High memory usage: {memory.percent:.1f}%"
        return True, f"Memory usage: {memory.percent:.1f}%"
    except Exception as e:
        return True, f"Memory check failed: {e}"

def verify_processed_images(output_folder, sample_size=100, logger=None):
    """Verify a sample of processed images"""
    if not os.path.exists(output_folder):
        return False, "Output folder doesn't exist"
    
    image_files = [f for f in os.listdir(output_folder) if f.lower().endswith('.jpg')]
    if not image_files:
        return False, "No processed images found"
    
    # Sample a subset for verification
    sample_files = random.sample(image_files, min(sample_size, len(image_files)))
    
    corrupt_files = []
    for filename in sample_files:
        try:
            with Image.open(os.path.join(output_folder, filename)) as img:
                # Verify image properties
                if img.size != TARGET_SIZE:
                    corrupt_files.append(f"{filename} - wrong size: {img.size}")
                elif img.mode != 'L':
                    corrupt_files.append(f"{filename} - wrong mode: {img.mode}")
        except Exception as e:
            corrupt_files.append(f"{filename} - corrupt: {e}")
    
    if corrupt_files:
        error_msg = f"Found {len(corrupt_files)} corrupt files: {corrupt_files[:5]}"
        if logger:
            logger.error(error_msg)
        return False, error_msg
    
    success_msg = f"Verified {len(sample_files)} images successfully"
    if logger:
        logger.info(success_msg)
    return True, success_msg

def get_folder_size_gb(folder_path):
    """Calculate folder size in GB"""
    total_size = 0
    if os.path.exists(folder_path):
        for dirpath, dirnames, filenames in os.walk(folder_path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                try:
                    total_size += os.path.getsize(filepath)
                except (OSError, FileNotFoundError):
                    pass
    return total_size / (1024**3)  # Convert to GB

def process_single_image_robust(file_path, output_folder, target_size, quality):
    """Process a single image with robust error handling"""
    try:
        # Check file size (skip extremely large files)
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        if file_size_mb > 500:  # Skip files larger than 500MB
            return False, f"File too large: {file_size_mb:.1f}MB"
        
        with Image.open(file_path) as img:
            # Check if image is reasonable size
            if img.width > 10000 or img.height > 10000:
                return False, f"Image dimensions too large: {img.width}x{img.height}"
            
            img_gray = img.convert("L")  # Convert to grayscale (single channel)
            
            # Resize using high-quality resampling
            resized_img = ImageOps.fit(img_gray, target_size, Image.Resampling.LANCZOS)
            
            # Generate output filename
            filename = os.path.basename(file_path)
            new_filename = os.path.splitext(filename)[0] + '.jpg'
            save_path = os.path.join(output_folder, new_filename)
            
            # Save as high-quality grayscale JPEG
            resized_img.save(save_path, format='JPEG', quality=quality, optimize=True)
            return True, None
            
    except MemoryError:
        return False, "Out of memory"
    except OSError as e:
        return False, f"OS error: {e}"
    except Exception as e:
        return False, f"Unexpected error: {e}"

def process_folder_images(source_path, output_folder, target_size, quality, logger=None, use_multiprocessing=True, num_workers=None):
    """Process all images in a folder with resume capability and multiprocessing"""
    print(f"\n📁 Processing folder: {os.path.basename(source_path)}")
    print(f"   Source: {source_path}")
    print(f"   Output: {output_folder}")
    
    # Check if source folder exists
    if not os.path.exists(source_path):
        print(f"❌ Source folder does not exist: {source_path}")
        if logger:
            logger.error(f"Source folder does not exist: {source_path}")
        return 0, 0
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Find all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(source_path, ext)))
    
    if not image_files:
        print(f"⚠️  No images found in {source_path}")
        if logger:
            logger.warning(f"No images found in {source_path}")
        return 0, 0
    
    # Get already processed files for resume capability
    processed_files = set()
    if os.path.exists(output_folder):
        processed_files = {os.path.splitext(f)[0] for f in os.listdir(output_folder) 
                          if f.lower().endswith('.jpg')}
    
    # Filter out already processed images
    remaining_files = []
    for file_path in image_files:
        filename_base = os.path.splitext(os.path.basename(file_path))[0]
        if filename_base not in processed_files:
            remaining_files.append(file_path)
    
    if len(remaining_files) < len(image_files):
        resume_msg = f"Found {len(image_files) - len(remaining_files):,} already processed images"
        print(f"   📄 {resume_msg}")
        print(f"   🔄 Resuming with {len(remaining_files):,} remaining images")
        if logger:
            logger.info(resume_msg)
    
    if not remaining_files:
        print(f"   ✅ All images already processed in {source_path}")
        return len(processed_files), 0
    
    print(f"   Found {len(remaining_files):,} images to process")
    
    # Calculate original folder size
    original_size_gb = get_folder_size_gb(source_path)
    print(f"   Original size: {original_size_gb:.2f} GB")
    
    # Check memory usage before processing
    memory_ok, memory_msg = check_memory_usage()
    if not memory_ok:
        print(f"   ⚠️  {memory_msg}")
        if logger:
            logger.warning(memory_msg)
    
    processed_count = 0
    error_count = 0
    
    # Process images with multiprocessing or single-threaded
    if use_multiprocessing and len(remaining_files) > 10:  # Only use multiprocessing for larger batches
        if num_workers is None:
            num_workers = min(mp.cpu_count(), 6)  # Cap at 6 to avoid overwhelming I/O
        
        print(f"   🚀 Using {num_workers} workers for parallel processing")
        
        # Process images in parallel
        process_func = partial(process_single_image_robust,
                              output_folder=output_folder,
                              target_size=target_size,
                              quality=quality)
        
        try:
            with mp.Pool(num_workers) as pool:
                results = list(tqdm(pool.imap(process_func, remaining_files),
                                   total=len(remaining_files),
                                   desc=f"Processing {os.path.basename(source_path)}"))
            
            # Count results
            for i, (success, error) in enumerate(results):
                if success:
                    processed_count += 1
                else:
                    error_count += 1
                    error_msg = f"Error processing {remaining_files[i]}: {error}"
                    if logger:
                        logger.error(error_msg)
                    # Only print first few errors to avoid spam
                    if error_count <= 5:
                        print(f"\n❌ {error_msg}")
                    elif error_count == 6:
                        print(f"\n❌ ... (additional errors logged to file)")
        
        except Exception as e:
            print(f"   ⚠️  Multiprocessing failed, falling back to single-threaded: {e}")
            if logger:
                logger.warning(f"Multiprocessing failed, falling back to single-threaded: {e}")
            use_multiprocessing = False
    
    # Single-threaded processing (fallback or for small batches)
    if not use_multiprocessing or len(remaining_files) <= 10:
        print(f"   🔄 Using single-threaded processing")
        progress_bar = tqdm(remaining_files, desc=f"Processing {os.path.basename(source_path)}")
        
        for file_path in progress_bar:
            success, error = process_single_image_robust(file_path, output_folder, target_size, quality)
            if success:
                processed_count += 1
            else:
                error_count += 1
                error_msg = f"Error processing {file_path}: {error}"
                if logger:
                    logger.error(error_msg)
                if error_count <= 5:
                    print(f"\n❌ {error_msg}")
                elif error_count == 6:
                    print(f"\n❌ ... (additional errors logged to file)")
        
        progress_bar.close()
    
    # Calculate processed folder size
    processed_size_gb = get_folder_size_gb(output_folder)
    compression_ratio = (original_size_gb - processed_size_gb) / original_size_gb * 100 if original_size_gb > 0 else 0
    
    print(f"   ✅ Processed: {processed_count:,} images")
    print(f"   ❌ Errors: {error_count:,} images")
    print(f"   📦 New size: {processed_size_gb:.2f} GB")
    print(f"   📉 Space saved: {compression_ratio:.1f}%")
    
    if logger:
        logger.info(f"Folder {source_path}: {processed_count} processed, {error_count} errors")
    
    # Verify processed images
    if processed_count > 0:
        verify_ok, verify_msg = verify_processed_images(output_folder, sample_size=min(100, processed_count), logger=logger)
        if verify_ok:
            print(f"   ✅ Verification: {verify_msg}")
        else:
            print(f"   ⚠️  Verification: {verify_msg}")
    
    return processed_count, error_count

def copy_csv_files(csv_files, output_base):
    """Copy CSV files to output directory"""
    print(f"\n📋 Copying CSV files...")
    
    copied_count = 0
    for csv_path in csv_files:
        if os.path.exists(csv_path):
            filename = os.path.basename(csv_path)
            dest_path = os.path.join(output_base, filename)
            try:
                shutil.copy2(csv_path, dest_path)
                print(f"   ✅ Copied: {filename}")
                copied_count += 1
            except Exception as e:
                print(f"   ❌ Error copying {filename}: {e}")
        else:
            print(f"   ⚠️  CSV file not found: {csv_path}")
    
    return copied_count

def create_dataset_info(output_base, total_processed, total_errors, total_size_gb):
    """Create a summary file with dataset information"""
    info = {
        "dataset_name": "Grand X-Ray Slam Resized Dataset (Grayscale)",
        "image_format": "Grayscale JPEG (single channel)",
        "target_size": TARGET_SIZE,
        "jpeg_quality": JPEG_QUALITY,
        "resampling_method": "LANCZOS",
        "total_images_processed": total_processed,
        "total_errors": total_errors,
        "total_size_gb": round(total_size_gb, 2),
        "folders_processed": [os.path.basename(folder) for folder in source_folders if os.path.exists(folder)],
        "space_savings": "Significant reduction from resizing + RGB→grayscale conversion"
    }
    
    info_path = os.path.join(output_base, "dataset_info.json")
    
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"\n📄 Dataset info saved to: dataset_info.json")
    return info_path

# --- MAIN PROCESSING SCRIPT ---

def main():
    print("🚀 Starting Grand X-Ray Image Resizing Process...")
    print("=" * 60)
    
    # Validate configuration first
    errors, warnings = validate_configuration()
    
    if errors:
        print("❌ Configuration Errors:")
        for error in errors:
            print(f"   • {error}")
        print("\nPlease fix these errors before proceeding.")
        return
    
    if warnings:
        print("⚠️  Configuration Warnings:")
        for warning in warnings:
            print(f"   • {warning}")
        
        response = input("\nContinue anyway? (y/N): ").strip().lower()
        if response != 'y':
            print("Process cancelled.")
            return
    
    # Setup logging
    logger = setup_logging(output_base_folder)
    logger.info("Starting Grand X-Ray Image Resizing Process")
    
    print("📋 Processing Configuration:")
    print(f"   • Target size: {TARGET_SIZE}")
    print(f"   • Format: Grayscale JPEG (single channel for X-ray images)")
    print(f"   • Quality: {JPEG_QUALITY}% (optimized for medical imaging)")
    print("   • Resampling: LANCZOS (high-quality)")
    print("   • Aspect ratio: Maintained by cropping")
    print(f"   • Output directory: {output_base_folder}")
    print(f"   • Multiprocessing: Enabled (up to {min(mp.cpu_count(), 6)} workers)")
    print("📁 Maintaining exact folder structure:")
    print("   Input: /Volumes/LaCie/grand_xray_slam/train1 → Output: /Volumes/LaCie/grand_xray_resized_384/train1")
    print("   Input: /Volumes/LaCie/grand_xray_slam/train2 → Output: /Volumes/LaCie/grand_xray_resized_384/train2")
    print("   Input: /Volumes/LaCie/grand_xray_slam/test1 → Output: /Volumes/LaCie/grand_xray_resized_384/test1")
    print("   Input: /Volumes/LaCie/grand_xray_slam/test2 → Output: /Volumes/LaCie/grand_xray_resized_384/test2")
    print("=" * 60)
    
    # Create base output directory
    os.makedirs(output_base_folder, exist_ok=True)
    
    total_processed = 0
    total_errors = 0
    
    # Process each source folder while maintaining exact structure
    for source_path in source_folders:
        if os.path.exists(source_path):
            # Extract folder name (train1, train2, test1, test2) to maintain structure
            folder_name = os.path.basename(source_path)
            output_folder = os.path.join(output_base_folder, folder_name)
            
            processed, errors = process_folder_images(
                source_path, output_folder, TARGET_SIZE, JPEG_QUALITY, logger=logger
            )
            
            total_processed += processed
            total_errors += errors
        else:
            warning_msg = f"Source folder not found: {source_path}"
            print(f"\n⚠️  {warning_msg}")
            logger.warning(warning_msg)
    
    # Copy CSV files
    csv_copied = copy_csv_files(csv_files, output_base_folder)
    
    # Calculate total output size
    total_output_size_gb = get_folder_size_gb(output_base_folder)
    
    # Create dataset info file
    create_dataset_info(output_base_folder, total_processed, total_errors, total_output_size_gb)
    
    # Final summary
    print("\n" + "=" * 60)
    print("🎉 PROCESSING COMPLETE!")
    print("=" * 60)
    print(f"📊 Total images processed: {total_processed:,}")
    print(f"❌ Total errors: {total_errors:,}")
    print(f"📋 CSV files copied: {csv_copied}")
    print(f"📦 Final dataset size: {total_output_size_gb:.2f} GB")
    print(f"📁 Output location: {output_base_folder}")
    print(f"💾 Space savings from: Resizing + RGB→Grayscale conversion")
    print(f"🔬 Optimized for: Medical X-ray image analysis")
    
    # Log final summary
    logger.info(f"Processing complete: {total_processed} images processed, {total_errors} errors")
    logger.info(f"Final dataset size: {total_output_size_gb:.2f} GB")
    
    # List final directory structure
    print(f"\n📁 Final directory structure:")
    if os.path.exists(output_base_folder):
        for item in sorted(os.listdir(output_base_folder)):
            item_path = os.path.join(output_base_folder, item)
            if os.path.isdir(item_path):
                img_count = len([f for f in os.listdir(item_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                size_gb = get_folder_size_gb(item_path)
                print(f"   📂 {item}/ ({img_count:,} images, {size_gb:.2f} GB)")
            else:
                print(f"   📄 {item}")
    
    print("\n✨ Dataset is ready for use in your ensemble models!")
    print("\n💡 Note: Make sure your LaCie drive has the expected structure:")
    print("   /Volumes/LaCie/grand_xray_slam/train1/")
    print("   /Volumes/LaCie/grand_xray_slam/train2/")
    print("   /Volumes/LaCie/grand_xray_slam/test1/")
    print("   /Volumes/LaCie/grand_xray_slam/test2/")
    print("   /Volumes/LaCie/grand_xray_slam/train1.csv")
    print("   /Volumes/LaCie/grand_xray_slam/train2.csv")
    print("   + submission CSV files")
    
    logger.info("Process completed successfully")

if __name__ == "__main__":
    main()