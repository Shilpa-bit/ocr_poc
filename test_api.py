"""
Test script for the Text Extraction Service
Run this script to test the API endpoints
"""

import requests
import json
from pathlib import Path

BASE_URL = "http://localhost:8000"

def test_health():
    """Test health check endpoint"""
    print("Testing GET /...")
    response = requests.get(f"{BASE_URL}/")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")
    return response.status_code == 200

def test_health_endpoint():
    """Test /health endpoint"""
    print("Testing GET /health...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")
    return response.status_code == 200

def test_info():
    """Test info endpoint"""
    print("Testing GET /info...")
    response = requests.get(f"{BASE_URL}/info")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")
    return response.status_code == 200

def test_extract_text(file_path):
    """Test single file text extraction"""
    print(f"Testing POST /extract-text with {file_path}...")
    
    if not Path(file_path).exists():
        print(f"File not found: {file_path}\n")
        return False
    
    with open(file_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(f"{BASE_URL}/extract-text", files=files)
    
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Extracted text length: {result.get('text_length', 'N/A')} characters")
    print(f"Extracted text preview: {result.get('text', '')[:200]}...\n")
    
    return response.status_code == 200

def test_batch_extract(file_paths):
    """Test batch file text extraction"""
    print(f"Testing POST /extract-text-batch with {len(file_paths)} files...")
    
    files = []
    for file_path in file_paths:
        if Path(file_path).exists():
            files.append(('files', open(file_path, 'rb')))
        else:
            print(f"File not found: {file_path}")
    
    if not files:
        print("No valid files to process\n")
        return False
    
    response = requests.post(f"{BASE_URL}/extract-text-batch", files=files)
    
    # Close open files
    for _, f in files:
        f.close()
    
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Successful: {result.get('successful', 0)}")
    print(f"Failed: {result.get('failed', 0)}\n")
    
    return response.status_code == 200

def test_invalid_file():
    """Test with invalid file format"""
    print("Testing POST /extract-text with invalid file format...")
    
    # Create a temporary invalid file
    invalid_file = "test_invalid.xyz"
    with open(invalid_file, 'w') as f:
        f.write("This is not a valid image or PDF")
    
    try:
        with open(invalid_file, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{BASE_URL}/extract-text", files=files)
        
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}\n")
        return response.status_code == 400
    finally:
        Path(invalid_file).unlink()

def main():
    """Run all tests"""
    print("=" * 50)
    print("Text Extraction Service - API Tests")
    print("=" * 50 + "\n")
    
    tests_passed = 0
    tests_total = 0
    
    # Test endpoints
    tests = [
        ("Health Check", test_health),
        ("Health Endpoint", test_health_endpoint),
        ("Service Info", test_info),
        ("Invalid File Format", test_invalid_file),
    ]
    
    for test_name, test_func in tests:
        tests_total += 1
        try:
            if test_func():
                print(f"✓ {test_name} - PASSED\n")
                tests_passed += 1
            else:
                print(f"✗ {test_name} - FAILED\n")
        except Exception as e:
            print(f"✗ {test_name} - ERROR: {str(e)}\n")
    
    # Test with actual files if they exist
    test_files = [
        ("sample.jpg", "Image File Extraction"),
        ("sample.pdf", "PDF File Extraction"),
    ]
    
    for file_path, test_name in test_files:
        if Path(file_path).exists():
            tests_total += 1
            try:
                if test_extract_text(file_path):
                    print(f"✓ {test_name} - PASSED\n")
                    tests_passed += 1
                else:
                    print(f"✗ {test_name} - FAILED\n")
            except Exception as e:
                print(f"✗ {test_name} - ERROR: {str(e)}\n")
    
    # Summary
    print("=" * 50)
    print(f"Tests Passed: {tests_passed}/{tests_total}")
    print("=" * 50)

if __name__ == "__main__":
    main()
