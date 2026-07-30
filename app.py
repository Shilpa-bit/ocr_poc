"""
Text Extraction Service - REST API
Extracts text from images (JPG, PNG, etc.) and PDF files
"""

from turtle import width
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pdf2image import convert_from_bytes
import io
import os
from pathlib import Path
from typing import Optional
import logging
import sys
import re
import time
import subprocess
import tempfile

try:
    import pexpect
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pexpect"])
    import pexpect

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s'
)
logger = logging.getLogger(__name__)
logger.debug("=" * 80)
logger.debug("Text Extraction Service Initialized")
logger.debug("=" * 80)

# ── Chandra GGUF OCR Configuration ──────────────────────────────────────────
MODEL_PATH = "/Users/shilpa/python/models/chandra-Q8_0.gguf"
MMPROJ_PATH = "/Users/shilpa/python/models/chandra-mmproj-q8_0.gguf"
LLAMA_CLI = "/opt/homebrew/bin/llama-cli"
GENERATION_TIMEOUT = 800  # seconds per image (for model response)

OCR_PROMPT = (
    "Extract all readable text from this image "
    "exactly as it appears. Include all handwritten "
    "and printed content. Preserve the layout."
)


# ── Terminal output cleaning ────────────────────────────────────────────────
def clean_terminal(raw: str) -> str:
    """Strip all terminal control sequences, backspace spinners, etc."""
    logger.debug(f"Cleaning terminal output: {len(raw)} chars")
    raw = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', raw)   # ANSI codes
    while '\x08' in raw:
        raw = re.sub(r'.\x08', '', raw)                 # backspace spinner
    raw = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]', '', raw)
    raw = raw.replace('\r\n', '\n').replace('\r', '\n')
    logger.debug(f"Terminal output cleaned to: {len(raw)} chars")
    return raw


# Patterns that are never part of the OCR response
_NOISE = re.compile(
    r'(^\s*Prompt\s*:|Generation\s*:|\bt/s\b|<__media__>|'
    r'available commands|/exit|/regen|/clear|/read|/image|'
    r'Loaded media|Loading model|llama_|ggml_|'
    r'modalities\s*:|build\s*:|model\s*:|'
    r'^\s*[|\\/-]\s*$|'       # spinner chars on their own line
    r'^\s*▄|^\s*██|'
    r'^\s*>\s*$)',             # bare prompt character
    re.IGNORECASE | re.MULTILINE
)


def extract_response(full_output: str) -> str:
    """
    Extract only the model's OCR response from the full terminal output.
    Looks for the OCR prompt echo, then takes everything after it.
    """
    logger.debug("Starting response extraction from model output")
    logger.debug(f"Total output size: {len(full_output)} bytes")
    
    cleaned = clean_terminal(full_output)
    lines = cleaned.split('\n')
    logger.debug(f"Output split into {len(lines)} lines")

    # Find where the OCR response starts — after the prompt echo
    anchor = OCR_PROMPT[:40].lower()
    start_idx = None
    logger.debug(f"Searching for anchor: '{anchor}'")
    
    for idx, line in enumerate(lines):
        if anchor in line.lower():
            start_idx = idx + 1
            logger.debug(f"Found OCR prompt at line {idx}, starting extraction from line {start_idx}")
            break

    # Fallback: after <__media__> marker
    if start_idx is None:
        logger.debug("Anchor not found, searching for <__media__> marker")
        for idx, line in enumerate(lines):
            if '<__media__>' in line:
                start_idx = idx + 1
                logger.debug(f"Found <__media__> at line {idx}")
                break

    # Last resort: skip the first 40% of lines (model loading noise)
    if start_idx is None:
        start_idx = max(0, int(len(lines) * 0.4))
        logger.debug(f"Using fallback strategy, starting from line {start_idx} (40% of {len(lines)} lines)")

    response_lines = []
    for line in lines[start_idx:]:
        stripped = line.strip()
        # Stop at a bare '>' prompt
        if re.match(r'^>\s*$', stripped):
            logger.debug("Reached end marker (bare >), stopping extraction")
            break
        # Skip noise lines
        if _NOISE.search(line):
            logger.debug(f"Skipping noise line: {line[:50]}")
            continue
        response_lines.append(stripped)

    # Trim blank lines at edges
    while response_lines and not response_lines[0]:
        response_lines.pop(0)
    while response_lines and not response_lines[-1]:
        response_lines.pop()

    result = '\n'.join(response_lines)
    logger.debug(f"Extraction complete: {len(response_lines)} lines extracted, {len(result)} chars total")
    return result


def read_until_done(child, timeout=800) -> str:
    """
    Read all output until generation stops.
    Detection: generation is done when no new text arrives for 3 seconds.
    """
    collected = ""
    deadline = time.time() + timeout
    last_new = time.time()
    chunk_count = 0

    logger.debug(f"Reading response from model (timeout: {timeout}s)")
    logger.debug("Waiting for model output...")
    
    while time.time() < deadline:
        try:
            chunk = child.read_nonblocking(size=4096, timeout=5)
            if chunk:
                collected += chunk
                last_new = time.time()
                chunk_count += 1
#                logger.debug(f"Chunk {chunk_count} received: {len(chunk)} bytes (total: {len(collected)} bytes)")
        except pexpect.TIMEOUT:
            # No new data in 2s — check if we're done
            silence = time.time() - last_new
            remaining_time = deadline - time.time()
            logger.debug(f"Timeout waiting for data. Silence: {silence:.1f}s, Remaining time: {remaining_time:.1f}s, Collected: {len(collected)} bytes")
            
            if silence > 3 and len(collected) > 50:
                # 3 seconds of silence after getting some text = done
                logger.debug(f"Model response complete after {silence:.1f}s silence. Total {chunk_count} chunks read.")
                break
        except pexpect.EOF:
            logger.debug(f"EOF received from model after {len(collected)} bytes and {chunk_count} chunks")
            break
    
    elapsed = time.time() - (deadline - timeout)
    logger.debug(f"Response reading finished: {len(collected)} total bytes in {elapsed:.1f}s")
    return collected


def run_ocr_on_image(image_path: Path) -> str:
    """
    Full OCR pipeline for one image using Chandra GGUF:
    1. Start llama-cli (fresh process per request)
    2. Wait for '>' prompt
    3. Send /image <path> → wait for 'Loaded media'
    4. Send OCR prompt
    5. Read response until generation stops (silence detection)
    6. Exit and cleanup
    
    Args:
        image_path: Path to image file
        
    Returns:
        Extracted text from image
    """
    logger.debug("="*80)
    logger.debug(f"Starting OCR processing for: {image_path}")
    logger.debug(f"Image file size: {image_path.stat().st_size / 1024:.1f} KB")
    logger.debug("="*80)

    cmd_list = [
        LLAMA_CLI,
        "-m", MODEL_PATH,
        "--mmproj", MMPROJ_PATH,
        "-ngl", "0",
        "-n", "2048",
        "--temp", "0.1"
    ]

    logger.debug(f"Command to execute: {cmd_list[0]} {' '.join(cmd_list[1:])}")
    logger.debug(f"Model path: {MODEL_PATH}")
    logger.debug(f"Multimodal projector: {MMPROJ_PATH}")

    try:
        # Step 1: Start fresh llama-cli process
        logger.info("Spawning llama-cli process...")
        child = pexpect.spawnu(
            cmd_list[0],
            args=cmd_list[1:],
            timeout=700,
            encoding='utf-8'
        )
        logger.debug("llama-cli process spawned successfully")

        logger.info("Step 1: Loading Chandra model...")
        logger.debug("Waiting for model initialization prompt (expecting '>')...")
        start_time = time.time()

        try:
            child.expect(r'>\s*', timeout=180)
            load_time = time.time() - start_time
            logger.info(f"✓ Model loaded successfully in {load_time:.1f}s")
            logger.debug("Received initial prompt, model is ready")
        except pexpect.TIMEOUT:
            logger.error("Model loading timeout after 180 seconds")
            raise
        except Exception as e:
            logger.error(f"Error during model loading: {str(e)}", exc_info=True)
            raise

        # Step 2: Load image
        logger.info(f"Step 2: Loading image into model context: {image_path}")
        logger.debug(f"Sending command: /image {image_path}")
        child.sendline(f'/image {image_path}')
        logger.debug("Image load command sent")

        # Wait for "Loaded media" — gives up to 60s
        logger.debug("Waiting for media load confirmation...")
        image_load_start = time.time()

        try:
            idx = child.expect(['Loaded media', r'>\s*', pexpect.TIMEOUT], timeout=600)
            image_load_time = time.time() - image_load_start

            if idx == 0:
                logger.info(f"✓ Image loaded in model context ({image_load_time:.1f}s)")
                logger.debug("Found 'Loaded media' confirmation")
                # Consume the '>' that follows
                try:
                    child.expect(r'>\s*', timeout=150)
                    logger.debug("Consumed following prompt marker")
                except pexpect.TIMEOUT:
                    logger.debug("No prompt marker found after image load (non-critical)")
            elif idx == 1:
                before = child.before or ""
                if 'Loaded media' in before:
                    logger.info(f"✓ Image loaded in model context (via prompt marker) ({image_load_time:.1f}s)")
                    logger.debug("Found 'Loaded media' in prompt context")
                else:
                    logger.warning(f"Image load confirmation not found (output: {before[:100]}...)")
            else:
                logger.error(f"Timeout waiting for image load after {image_load_time:.1f}s")
        except Exception as e:
            logger.error(f"Error loading image: {str(e)}", exc_info=True)
            raise

        # Brief pause to ensure image is fully in context
        logger.debug("Waiting 1s for image to be fully processed...")
        time.sleep(1)
        logger.debug("Image processing complete")

        # Step 3: Send OCR prompt
        logger.info("Step 3: Sending OCR prompt to model")
        logger.debug(f"OCR prompt: {OCR_PROMPT[:50]}...")
        child.sendline(OCR_PROMPT)
        logger.debug("OCR prompt sent, waiting for model response...")

        # Step 4: Read response using silence detection
        logger.info("Step 4: Reading model response (with silence detection)")
        response_start = time.time()
        response_raw = read_until_done(child, timeout=GENERATION_TIMEOUT)
        response_time = time.time() - response_start

        logger.info(f"✓ Response received in {response_time:.1f}s ({len(response_raw)} bytes)")
        logger.debug(f"Raw response preview: {response_raw[:200]}...")

        return response_raw

    except Exception as e:
        logger.error(f"Error during OCR processing: {str(e)}", exc_info=True)
        raise
    finally:
        logger.debug("Cleaning up: sending /exit command to llama-cli")
        try:
            child.sendline('/exit')
            logger.debug("Exit command sent, waiting for process termination...")
            child.expect(pexpect.EOF, timeout=15)
            logger.debug("Process terminated cleanly")
        except Exception as e:
            logger.debug(f"Force terminating process: {str(e)}")
            child.terminate(force=True)
            logger.debug("Process force-terminated")


# Initialize FastAPI app
app = FastAPI(
    title="Text Extraction Service",
    description="REST API for extracting text from images and PDF documents",
    version="1.0.0"
)

# Add CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Supported file types
SUPPORTED_IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}
SUPPORTED_DOCUMENT_FORMATS = {'.pdf'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@app.get("/")
async def root():
    """Health check endpoint"""
    logger.debug("GET / - Root health check endpoint called")
    return {
        "status": "healthy",
        "service": "Text Extraction Service",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Health check for deployment monitoring"""
    logger.debug("GET /health - Health check endpoint called")
    return {"status": "ok"}


@app.post("/extract-text")
async def extract_text(file: UploadFile = File(...)):
    """
    Extract text from an uploaded image or PDF file
    
    Args:
        file: Image (JPG, PNG, etc.) or PDF file
        
    Returns:
        JSON response with extracted text
    """
    logger.debug("="*80)
    logger.info("POST /extract-text - Single file text extraction request received")
    logger.debug("="*80)
    
    try:
        # Validate file
        if not file.filename:
            logger.warning("No file provided in request")
            raise HTTPException(status_code=400, detail="No file provided")
        
        logger.info(f"Processing file: {file.filename}")
        
        # Check file extension
        file_ext = Path(file.filename).suffix.lower()
        logger.debug(f"File extension: {file_ext}")
        
        if file_ext not in SUPPORTED_IMAGE_FORMATS and file_ext not in SUPPORTED_DOCUMENT_FORMATS:
            logger.error(f"Unsupported file format: {file_ext}")
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format. Supported formats: {SUPPORTED_IMAGE_FORMATS | SUPPORTED_DOCUMENT_FORMATS}"
            )
        
        # Read file content
        logger.debug("Reading file content...")
        content = await file.read()
        file_size_mb = len(content) / (1024 * 1024)
        logger.info(f"File read successfully: {file_size_mb:.2f} MB")
        
        # Check file size
        if len(content) > MAX_FILE_SIZE:
            logger.error(f"File size {file_size_mb:.2f} MB exceeds maximum of {MAX_FILE_SIZE / (1024*1024):.0f} MB")
            raise HTTPException(
                status_code=413,
                detail=f"File size exceeds maximum limit of {MAX_FILE_SIZE / (1024*1024):.0f} MB"
            )
        
        # Extract text based on file type
        logger.info(f"Starting text extraction for {file.filename}")
        process_start = time.time()
        
        if file_ext in SUPPORTED_IMAGE_FORMATS:
            logger.debug(f"Processing as image: {file_ext}")
            extracted_text = extract_from_image(content)
        else:  # PDF
            logger.debug("Processing as PDF document")
            extracted_text = extract_from_pdf(content)
        
        process_time = time.time() - process_start
        logger.info(f"✓ Successfully extracted text from {file.filename} in {process_time:.1f}s")
        logger.debug(f"Extracted text length: {len(extracted_text)} characters")
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "filename": file.filename,
                "file_type": file_ext[1:],  # Remove the dot
                "text": extracted_text,
                "text_length": len(extracted_text)
            }
        )
        
    except HTTPException as e:
        logger.error(f"HTTP Exception (Status {e.status_code}): {e.detail}")
        raise e
    except Exception as e:
        logger.error(f"Unexpected error processing file: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing file: {str(e)}"
        )


@app.post("/extract-text-batch")
async def extract_text_batch(files: list[UploadFile] = File(...)):
    """
    Extract text from multiple files at once
    
    Args:
        files: List of image or PDF files
        
    Returns:
        JSON response with extracted text from all files
    """
    logger.debug("="*80)
    logger.info(f"POST /extract-text-batch - Batch extraction requested for {len(files)} file(s)")
    logger.debug("="*80)
    
    results = []
    batch_start = time.time()
    
    for file_idx, file in enumerate(files, 1):
        logger.debug(f"\nProcessing file {file_idx}/{len(files)}")
        try:
            # Validate file
            if not file.filename:
                logger.warning(f"File {file_idx}: No filename provided")
                results.append({
                    "status": "error",
                    "filename": "unknown",
                    "error": "No filename provided"
                })
                continue
            
            logger.info(f"File {file_idx}: Processing {file.filename}")
            
            # Check file extension
            file_ext = Path(file.filename).suffix.lower()
            logger.debug(f"File {file_idx}: Extension detected: {file_ext}")
            
            if file_ext not in SUPPORTED_IMAGE_FORMATS and file_ext not in SUPPORTED_DOCUMENT_FORMATS:
                logger.error(f"File {file_idx}: Unsupported format {file_ext}")
                results.append({
                    "status": "error",
                    "filename": file.filename,
                    "error": f"Unsupported file format: {file_ext}"
                })
                continue
            
            # Read file content
            logger.debug(f"File {file_idx}: Reading content...")
            content = await file.read()
            file_size_mb = len(content) / (1024 * 1024)
            logger.debug(f"File {file_idx}: Read {file_size_mb:.2f} MB")
            
            # Check file size
            if len(content) > MAX_FILE_SIZE:
                logger.error(f"File {file_idx}: Size {file_size_mb:.2f} MB exceeds limit")
                results.append({
                    "status": "error",
                    "filename": file.filename,
                    "error": f"File size exceeds limit"
                })
                continue
            
            # Extract text
            logger.debug(f"File {file_idx}: Starting text extraction")
            file_start = time.time()
            
            if file_ext in SUPPORTED_IMAGE_FORMATS:
                logger.debug(f"File {file_idx}: Processing as image format {file_ext}")
                extracted_text = extract_from_image(content)
            else:
                logger.debug(f"File {file_idx}: Processing as PDF")
                extracted_text = extract_from_pdf(content)
            
            file_time = time.time() - file_start
            logger.info(f"✓ File {file_idx}: Extraction completed in {file_time:.1f}s ({len(extracted_text)} chars)")
            
            results.append({
                "status": "success",
                "filename": file.filename,
                "file_type": file_ext[1:],
                "text": extracted_text,
                "text_length": len(extracted_text)
            })
            
        except Exception as e:
            logger.error(f"File {file_idx}: Error - {str(e)}", exc_info=True)
            results.append({
                "status": "error",
                "filename": file.filename if 'file' in locals() and file.filename else f"File_{file_idx}",
                "error": str(e)
            })
    
    batch_time = time.time() - batch_start
    successful = sum(1 for r in results if r["status"] == "success")
    failed = sum(1 for r in results if r["status"] == "error")
    
    logger.info("="*80)
    logger.info(f"Batch processing complete: {successful} successful, {failed} failed in {batch_time:.1f}s")
    logger.info("="*80)
    
    return JSONResponse(
        status_code=200,
        content={
            "status": "batch_complete",
            "total_files": len(files),
            "successful": successful,
            "failed": failed,
            "results": results
        }
    )

def reduce_image_resolution_pillow(img) -> Image.Image:
    """
    Reduces the resolution of an image using Pillow's resize() method.

    :param input_path: Path to the original image.
    :param output_path: Path to save the reduced-resolution image.
    :param new_size: A tuple (width, height) for the new resolution.
    """
    try:
        #img = Image.open(input_path)
        logger.debug(f"Image successfully open....... Original size: {img.size}")
        width, height = img.size
        new_width = 500
        new_height = int((new_width / width) * height)

        resized_img = img.resize((new_width, new_height))
        logger.debug(f"Image successfully resized... New size: {resized_img.size}")
        
    except IOError as e:
        logger.debug(f"Error processing image: {e}")
        
    return resized_img

def convert_to_greyscale(image: Image.Image) -> Image.Image:
    """
    Convert an image to greyscale (L mode)
    
    Args:
        image: PIL Image object
        
    Returns:
        Greyscale PIL Image object
    """
    logger.info("Converting image to greyscale...")
    logger.debug(f"Original image mode: {image.mode}, Size: {image.size}")
    
    # Convert to greyscale (L mode)
    greyscale_image = image.convert('L')
    
    logger.debug(f"Greyscale conversion complete - Mode: {greyscale_image.mode}")
    logger.info(f"✓ Image successfully converted to greyscale")
    
    return greyscale_image

def extract_from_image(image_data: bytes) -> str:
    """
    Extract text from image data using Chandra GGUF vision model
    Args:
        image_data: Binary image data
    Returns:
        Extracted text
    """
    logger.info("extract_from_image() called")
    logger.debug(f"Image data size: {len(image_data) / 1024:.2f} KB")
    
    tmp_path = None
    try:
        # Create a temporary file for the image
        logger.debug("Creating temporary file for image...")
# for lossless save as png, to save small file size use jpg
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
            tmp_file.write(image_data)
            tmp_path = tmp_file.name
        logger.debug(f"Temporary file created: {tmp_path}")
        
        try:
            # Validate image format by opening it
            logger.debug("Opening and validating image format...")
            image = Image.open(io.BytesIO(image_data))
            logger.debug(f"Image format: {image.format}, Mode: {image.mode}, Size: {image.size}")
            
            # Convert RGBA to RGB if necessary
            if image.mode == 'RGBA':
                logger.debug("Image is RGBA, converting to RGB...")
                rgb_image = Image.new('RGB', image.size, (255, 255, 255))
                rgb_image.paste(image, mask=image.split()[3])
                image = rgb_image
                logger.debug("Image conversion to RGB complete")
            
            # Log size before greyscale conversion
            size_before = image.size
            logger.info(f"Image dimensions before greyscale conversion: {size_before[0]}x{size_before[1]} pixels")
                      
            # Convert to greyscale
            greyscale_image = convert_to_greyscale(image)
            size_after = greyscale_image.size
                        
            # Log conversion success with before/after sizes
            logger.info(f"✓ Greyscale conversion successful - Display size before: {size_before[0]}x{size_before[1]}, Display size after: {size_after[0]}x{size_after[1]}")
            logger.debug(f"Image mode change: RGB → {greyscale_image.mode}")
                        
            # Save the greyscale image to the temp file as PNG (lossless for maximum accuracy)
            #logger.debug(f"Saving greyscale image to {tmp_path} as PNG (lossless)...")
            #greyscale_image.save(tmp_path, 'PNG')
            #saved_file_size_kb = os.path.getsize(tmp_path) / 1024
            #logger.info(f"✓ Greyscale image saved successfully - File size: {saved_file_size_kb:.2f} KB (lossless PNG for OCR accuracy)")
            #logger.debug(f"PNG lossless compression preserves text details for maximum extraction accuracy")
                  
            # Assuming your AI model requires an input of 256x256 pixels
            #target_size = (256, 256) 
            logger.debug(f" greyscale image to be resized...")
            resized_image = reduce_image_resolution_pillow(greyscale_image)
            
            resized_image.save(tmp_path, optimize=True, quality=70)
            logger.debug(f"resized Image successfully  and saved to : {tmp_path}")
            saved_file_size_kb = os.path.getsize(tmp_path) / 1024
            logger.info(f"✓ Resized image saved successfully - File size: {saved_file_size_kb:.2f} KB")

            # Prepare OCR job function which will perform OCR and clean temp file
            def _do_ocr_and_cleanup(path=tmp_path):
                logger.info(f"OCR job starting for temp image: {path}")
                try:
                    response_raw = run_ocr_on_image(Path(path))
                    logger.debug(f"Raw response from model: {len(response_raw)} bytes")
                    extracted = extract_response(response_raw)
                    logger.debug(f"Extracted text: {len(extracted)} characters")
                    return extracted.strip()
                finally:
                    try:
                        if os.path.exists(path):
                            os.unlink(path)
                            logger.debug(f"Temporary file deleted by worker: {path}")
                    except Exception:
                        logger.exception(f"Failed to delete temporary file: {path}")

            # Submit the OCR job (direct call, no queue)
            logger.info("Running OCR on prepared image")
            extracted_text = _do_ocr_and_cleanup(tmp_path)
            logger.info("OCR processing complete")
            
            if not extracted_text or len(extracted_text) < 10:
                logger.warning(f"Model returned minimal response: {len(extracted_text)} chars")
            else:
                logger.info(f"✓ Image extraction complete: {len(extracted_text)} characters extracted")
                logger.info(f"extracted_text: {extracted_text.strip()}")
            
            return extracted_text.strip()
        
        finally:
            # Clean up temporary file
            if tmp_path and os.path.exists(tmp_path):
                logger.debug(f"Cleaning up temporary file: {tmp_path}")
                os.unlink(tmp_path)
                logger.debug("Temporary file deleted")
        
    except Exception as e:
        logger.error(f"Error extracting text from image: {str(e)}", exc_info=True)
        # Clean up on error
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except:
                logger.debug(f"Failed to delete temp file on error: {tmp_path}")
        raise Exception(f"Failed to extract text from image: {str(e)}")


def extract_from_pdf(pdf_data: bytes) -> str:
    """
    Extract text from PDF by converting pages to images and using Chandra GGUF model
    
    Args:
        pdf_data: Binary PDF data
        
    Returns:
        Extracted text from all pages
    """
    logger.info("extract_from_pdf() called")
    logger.debug(f"PDF data size: {len(pdf_data) / (1024 * 1024):.2f} MB")
    
    try:
        # Convert PDF pages to images
        logger.info("Converting PDF pages to images...")
        convert_start = time.time()
        images = convert_from_bytes(pdf_data)
        convert_time = time.time() - convert_start
        
        logger.info(f"✓ PDF converted to {len(images)} page image(s) in {convert_time:.1f}s")
        logger.debug(f"Page details: {[f'{img.size[0]}x{img.size[1]}' for img in images]}")
        
        all_text = []
        total_pages = len(images)
        
        for page_num, image in enumerate(images, 1):
            logger.info(f"Processing PDF page {page_num}/{total_pages}")
            logger.debug(f"Page {page_num}: Size {image.size}, Mode: {image.mode}")
            
            tmp_path = None
            try:
                # Save image temporarily for OCR
                logger.debug(f"Page {page_num}: Creating temporary image file...")
                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                    tmp_path = tmp_file.name
                
                try:
                    logger.debug(f"Page {page_num}: Saving to {tmp_path} as PNG (lossless)...")
                    image.save(tmp_path, 'PNG')
                    saved_size_kb = os.path.getsize(tmp_path) / 1024
                    logger.debug(f"Page {page_num}: Image saved as lossless PNG, size: {saved_size_kb:.2f} KB")
                    
                    # Extract text from each page using Chandra model (via OCR worker)
                    logger.info(f"Page {page_num}: Submitting OCR job to worker...")
                    def _do_pdf_page_ocr(path=tmp_path, pnum=page_num):
                        logger.info(f"OCR job starting for PDF page {pnum}, temp: {path}")
                        try:
                            start = time.time()
                            response_raw = run_ocr_on_image(Path(path))
                            dur = time.time() - start
                            logger.info(f"OCR process for page {pnum} took {dur:.1f}s")
                            text = extract_response(response_raw)
                            return text
                        finally:
                            try:
                                if os.path.exists(path):
                                    os.unlink(path)
                                    logger.debug(f"Temporary page file deleted by worker: {path}")
                            except Exception:
                                logger.exception(f"Failed to delete temporary page file: {path}")

                    page_start = time.time()
                    text = _do_pdf_page_ocr(tmp_path, page_num)
                    page_time = time.time() - page_start
                    logger.info(f"✓ Page {page_num}: Extraction complete in {page_time:.1f}s ({len(text)} chars)")
                    
                    if text.strip():
                        all_text.append(f"--- Page {page_num} ---\n{text}")
                        logger.debug(f"Page {page_num}: Added {len(text)} characters to result")
                    else:
                        logger.warning(f"Page {page_num}: No text extracted")
                        all_text.append(f"--- Page {page_num} ---\n[No text extracted]")
                
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        logger.debug(f"Page {page_num}: Deleting temporary file")
                        os.unlink(tmp_path)
                
            except Exception as e:
                logger.error(f"Page {page_num}: Error during extraction: {str(e)}", exc_info=True)
                all_text.append(f"--- Page {page_num} ---\n[Error extracting text: {str(e)}]")
                # Clean up on error
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except:
                        pass
        
        result = "\n\n".join(all_text).strip()
        logger.info(f"✓ PDF extraction complete: {len(images)} pages, {len(result)} total characters")
        return result
        
    except Exception as e:
        logger.error(f"Error processing PDF: {str(e)}", exc_info=True)
        raise Exception(f"Failed to process PDF: {str(e)}")


@app.get("/info")
async def info():
    """Get service information and supported formats"""
    logger.debug("GET /info - Service information endpoint called")
    logger.debug(f"Model path: {MODEL_PATH}")
    logger.debug(f"Multimodal projector: {MMPROJ_PATH}")
    logger.debug(f"llama-cli: {LLAMA_CLI}")
    
    return {
        "service": "Text Extraction Service",
        "version": "1.0.0",
        "endpoints": {
            "GET /": "Health check",
            "GET /health": "Health status",
            "POST /extract-text": "Extract text from single file",
            "POST /extract-text-batch": "Extract text from multiple files",
            "GET /info": "Service information"
        },
        "supported_formats": {
            "images": list(SUPPORTED_IMAGE_FORMATS),
            "documents": list(SUPPORTED_DOCUMENT_FORMATS)
        },
        "constraints": {
            "max_file_size_mb": MAX_FILE_SIZE / (1024 * 1024)
        },
        "model_configuration": {
            "model_path": MODEL_PATH,
            "mmproj_path": MMPROJ_PATH,
            "llama_cli_path": LLAMA_CLI,
            "generation_timeout_seconds": GENERATION_TIMEOUT
        }
    }


if __name__ == "__main__":
    import uvicorn
    logger.info("="*80)
    logger.info("🚀 STARTING TEXT EXTRACTION SERVICE 🚀")
    logger.info("="*80)
    logger.info(f"Service: Text Extraction Service v1.0.0")
    logger.info(f"Model: Chandra GGUF")
    logger.info(f"Host: 0.0.0.0")
    logger.info(f"Port: 8000")
    logger.info(f"Model Path: {MODEL_PATH}")
    logger.info(f"Multimodal Projector: {MMPROJ_PATH}")
    logger.info(f"llama-cli: {LLAMA_CLI}")
    logger.info(f"Max file size: {MAX_FILE_SIZE / (1024*1024):.0f} MB")
    logger.info(f"Generation timeout: {GENERATION_TIMEOUT}s")
    logger.info("="*80)
    
    try:
        uvicorn.run(app, host="0.0.0.0", port=8000)
    except Exception as e:
        logger.error(f"Failed to start service: {str(e)}", exc_info=True)
        raise
