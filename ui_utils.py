"""
Utility functions for the Streamlit RAG UI application.
Handles citation extraction, PDF path retrieval, and namespace management.
"""

import re
import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)

# Base path for PDF files - AUTO-DETECTED relative to this file
# This assumes your folder structure is:
# /project_root
#    /src/data/raw
#    ui_utils.py
PDF_BASE_PATH = Path(__file__).parent / "src" / "data" / "raw"

# In ui_utils.py

def extract_citations_from_response(response: str) -> Tuple[str, List[int]]:
    """
    Extract citations (page numbers) from the agent's response.
    Handles: "pages 34, 36", "34-36", "34 and 36", etc.
    """
    try:
        # 1. Capture patterns like "pages 10, 11" or "(page 5)"
        # We capture the whole string of numbers first
        pattern = r'\b(?:page[s]?|p\.)\s*:?\s*([0-9, \-and&]+)\b'
        
        page_numbers = set()
        matches = re.finditer(pattern, response, re.IGNORECASE)
        
        for match in matches:
            number_string = match.group(1)
            # Replace "and" or "&" with commas, then split by comma
            cleaned_string = re.sub(r'\b(and|&)\b', ',', number_string)
            parts = [p.strip() for p in cleaned_string.split(',')]
            
            for part in parts:
                if not part: continue
                
                # Handle ranges "34-36"
                if '-' in part:
                    try:
                        start, end = map(int, part.split('-'))
                        page_numbers.update(range(start, end + 1))
                    except ValueError:
                        pass
                # Handle single numbers "34"
                else:
                    try:
                        # Filter out non-digits (like stray spaces)
                        num = int(''.join(filter(str.isdigit, part)))
                        page_numbers.add(num)
                    except ValueError:
                        pass
        
        # 2. OPTIONAL: Remove the "## References" text block so it doesn't show up twice
        # Find where "## References" starts and cut the string there
        if "## References" in response:
            cleaned_response = response.split("## References")[0].strip()
        else:
            cleaned_response = response
            
        return cleaned_response, sorted(list(page_numbers))
    
    except Exception as e:
        logger.error(f"Error extracting citations: {e}")
        return response, []

# ... (Keep the rest of your functions: get_pdf_path_from_namespace, etc. exactly as they were) ...
# Just make sure PDF_BASE_PATH at the top of this file is correct.

def get_pdf_path_from_namespace(namespace: str) -> Optional[Path]:
    try:
        if not namespace:
            return None
        namespace_path = PDF_BASE_PATH / namespace
        if not namespace_path.exists():
            return None
        pdf_files = sorted(namespace_path.glob("*.pdf"))
        if not pdf_files:
            return None
        return pdf_files[0]
    except Exception as e:
        logger.error(f"Error retrieving PDF path: {e}")
        return None

def get_all_pdfs_in_namespace(namespace: str) -> List[Path]:
    try:
        if not namespace: return []
        namespace_path = PDF_BASE_PATH / namespace
        if not namespace_path.exists(): return []
        return sorted(namespace_path.glob("*.pdf"))
    except Exception:
        return []

def get_all_namespaces() -> List[str]:
    try:
        if not PDF_BASE_PATH.exists():
            logger.warning(f"PDF Path not found: {PDF_BASE_PATH}")
            return []
        namespaces = [d.name for d in PDF_BASE_PATH.iterdir() if d.is_dir() and not d.name.startswith('.')]
        return sorted(namespaces)
    except Exception:
        return []

def validate_pdf_access(pdf_path: Path) -> bool:
    try:
        return pdf_path.exists() and os.access(pdf_path, os.R_OK)
    except Exception:
        return False

def filter_valid_page_numbers(page_numbers: List[int], pdf_path: Path) -> List[int]:
    # Simple pass-through if pypdf isn't working to avoid blocking the UI
    return page_numbers

def get_pdf_from_response_match(response_text: str, namespace: str) -> Optional[Path]:
    """
    Smartly finds the correct PDF based on years (e.g., 2024, 2017) found in the agent's response.
    """
    try:
        if not namespace or not response_text:
            return None
            
        all_pdfs = get_all_pdfs_in_namespace(namespace)
        
        # 1. Extract years from the agent's response (e.g., "2024", "2017")
        # We look for 4-digit numbers starting with 20 or 19
        years_in_response = re.findall(r'\b(20\d{2}|19\d{2})\b', response_text)
        
        if not years_in_response:
            return None
            
        # 2. Look for a PDF that matches the LAST year mentioned (usually the most relevant one)
        target_year = years_in_response[-1]
        
        for pdf_file in all_pdfs:
            if target_year in pdf_file.name:
                return pdf_file
                
        return None
        
    except Exception as e:
        logger.error(f"Error matching PDF from response: {e}")
        return None