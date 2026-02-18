"""
.NET Codebase Indexer.
Crawls, chunks, and prepares .NET code for vector embedding.
"""

import os
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Optional
import chardet
from helpers.config import load_config
from helpers.logging import setup_logging

logger = setup_logging()


class DotNetCodeIndexer:
    """
    Intelligent indexer for .NET codebases.
    
    Features:
    - File-type aware chunking (C#, ASPX, SQL, JS)
    - Metadata extraction (symbols, modules, file paths)
    - Security scanning (secrets detection)
    - Encoding detection
    - Exclusion patterns
    """
    
    def __init__(self, source_path: str, config: dict):
        """
        Initialize indexer.
        
        Args:
            source_path: Path to .NET solution folder
            config: RAG configuration dict from config.yaml
        """
        self.source_path = Path(source_path)
        self.config = config
        self.include_exts = set(config["include_extensions"])
        self.exclude_patterns = config["exclude_patterns"]
        
        # Security: patterns for detecting secrets
        self.secret_patterns = [
            re.compile(r'password\s*=\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'connectionstring\s*=\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'api[_-]?key\s*[=:]\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'secret\s*[=:]\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'token\s*[=:]\s*["\'].+["\']', re.IGNORECASE),
        ]
    
    def should_exclude(self, file_path: Path) -> bool:
        """
        Check if file matches exclusion patterns.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if file should be excluded
        """
        try:
            rel_path = str(file_path.relative_to(self.source_path))
        except ValueError:
            # Path is outside source_path
            return True
        
        for pattern in self.exclude_patterns:
            if pattern.endswith("/"):
                # Directory pattern
                if pattern.rstrip("/") in rel_path.split(os.sep):
                    return True
            elif "*" in pattern:
                # Wildcard pattern
                import fnmatch
                if fnmatch.fnmatch(rel_path, pattern):
                    return True
            elif rel_path.endswith(pattern):
                return True
        
        return False
    
    def scan_for_secrets(self, content: str, file_path: str) -> List[str]:
        """
        Detect potential secrets in code.
        
        Args:
            content: File content
            file_path: Path for logging
            
        Returns:
            List of warning messages
        """
        findings = []
        for pattern in self.secret_patterns:
            matches = pattern.findall(content)
            if matches:
                for match in matches[:3]:  # Limit to 3 per file
                    findings.append(
                        f"⚠️  Potential secret in {file_path}: {match[:50]}..."
                    )
        return findings
    
    def detect_encoding(self, file_path: Path) -> str:
        """
        Detect file encoding using chardet.
        
        Args:
            file_path: Path to file
            
        Returns:
            Encoding name (e.g., 'utf-8')
        """
        try:
            with open(file_path, 'rb') as f:
                result = chardet.detect(f.read(10000))  # Read first 10KB
            return result['encoding'] or 'utf-8'
        except Exception:
            return 'utf-8'
    
    def read_file_safe(self, file_path: Path) -> Optional[str]:
        """
        Read file with encoding detection and error handling.
        
        Args:
            file_path: Path to file
            
        Returns:
            File content or None if read failed
        """
        try:
            encoding = self.detect_encoding(file_path)
            with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                return f.read()
        except Exception as e:
            logger.warning(f"❌ Failed to read {file_path}: {e}")
            return None
    
    def chunk_csharp(self, content: str, max_size: int = 2000) -> List[str]:
        """
        Split C# code by class/method boundaries.
        
        Strategy:
        1. Find all class declarations
        2. If class is small enough, keep it whole
        3. If class is too large, split by methods
        
        Args:
            content: C# source code
            max_size: Maximum chunk size in characters
            
        Returns:
            List of code chunks
        """
        chunks = []
        
        # Regex for class declarations
        class_pattern = re.compile(
            r'(public|private|protected|internal)\s+(class|interface|struct)\s+\w+',
            re.MULTILINE
        )
        class_matches = list(class_pattern.finditer(content))
        
        if not class_matches:
            # No classes found, use sliding window
            return self.chunk_by_sliding_window(content, max_size)
        
        for i, match in enumerate(class_matches):
            start = match.start()
            end = class_matches[i + 1].start() if i + 1 < len(class_matches) else len(content)
            
            class_code = content[start:end]
            
            if len(class_code) > max_size:
                # Class too large, split by methods
                method_pattern = re.compile(
                    r'(public|private|protected|internal)\s+\w+\s+\w+\s*\(',
                    re.MULTILINE
                )
                method_matches = list(method_pattern.finditer(class_code))
                
                if method_matches:
                    for j, m in enumerate(method_matches):
                        m_start = m.start()
                        m_end = method_matches[j + 1].start() if j + 1 < len(method_matches) else len(class_code)
                        method_chunk = class_code[m_start:m_end].strip()
                        if method_chunk:
                            chunks.append(method_chunk)
                else:
                    # No methods found, add class as-is
                    chunks.append(class_code)
            else:
                # Class fits in chunk
                chunks.append(class_code)
        
        return [c for c in chunks if c.strip()]
    
    def chunk_aspx(self, content: str, max_size: int = 1500) -> List[str]:
        """
        Split ASPX/ASCX by server control blocks.
        
        Strategy:
        1. Find all <asp:...> controls
        2. Extract content before, inside, and after controls
        
        Args:
            content: ASPX markup
            max_size: Maximum chunk size
            
        Returns:
            List of markup chunks
        """
        control_pattern = re.compile(
            r'<asp:\w+[^>]*>.*?</asp:\w+>',
            re.DOTALL
        )
        chunks = []
        
        last_end = 0
        for match in control_pattern.finditer(content):
            # Add content before control
            if match.start() > last_end:
                pre_chunk = content[last_end:match.start()].strip()
                if pre_chunk and len(pre_chunk) > 50:  # Ignore tiny fragments
                    chunks.append(pre_chunk)
            
            # Add control itself
            control_chunk = match.group(0)
            chunks.append(control_chunk)
            last_end = match.end()
        
        # Add remaining content
        if last_end < len(content):
            remaining = content[last_end:].strip()
            if remaining and len(remaining) > 50:
                chunks.append(remaining)
        
        # Fallback if no controls found
        if not chunks:
            return self.chunk_by_sliding_window(content, max_size)
        
        return chunks
    
    def chunk_sql(self, content: str, max_size: int = 3000) -> List[str]:
        """
        Split SQL by stored procedures/functions.
        
        Strategy:
        1. Find CREATE PROCEDURE/FUNCTION statements
        2. Extract each proc/func as a chunk
        
        Args:
            content: SQL source code
            max_size: Maximum chunk size
            
        Returns:
            List of SQL chunks
        """
        proc_pattern = re.compile(
            r'(CREATE|ALTER)\s+(PROCEDURE|FUNCTION)\s+[\w.]+.*?(?=GO|CREATE|ALTER|$)',
            re.DOTALL | re.IGNORECASE
        )
        
        chunks = []
        for match in proc_pattern.finditer(content):
            chunk = match.group(0).strip()
            if chunk:
                chunks.append(chunk)
        
        if not chunks:
            # No procs found, use sliding window
            return self.chunk_by_sliding_window(content, max_size)
        
        return chunks
    
    def chunk_by_sliding_window(
        self,
        content: str,
        max_size: int,
        overlap: int = 200
    ) -> List[str]:
        """
        Generic sliding window chunking.
        
        Args:
            content: Text content
            max_size: Maximum chunk size
            overlap: Overlap between chunks
            
        Returns:
            List of chunks
        """
        chunks = []
        start = 0
        
        while start < len(content):
            end = start + max_size
            chunk = content[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - overlap
            
            # Prevent infinite loop
            if start >= len(content):
                break
        
        return chunks
    
    def chunk_file(self, file_path: Path, content: str) -> List[str]:
        """
        Route to appropriate chunking strategy based on file type.
        
        Args:
            file_path: Path to file
            content: File content
            
        Returns:
            List of chunks
        """
        ext = file_path.suffix.lower()
        chunking_cfg = self.config["chunking"]
        
        if ext == ".cs":
            max_size = chunking_cfg["cs"]["max_chunk_size"]
            return self.chunk_csharp(content, max_size)
        
        elif ext in [".aspx", ".ascx", ".master"]:
            max_size = chunking_cfg["aspx"]["max_chunk_size"]
            return self.chunk_aspx(content, max_size)
        
        elif ext == ".sql":
            max_size = chunking_cfg["sql"]["max_chunk_size"]
            return self.chunk_sql(content, max_size)
        
        elif ext == ".js":
            max_size = chunking_cfg["js"]["max_chunk_size"]
            return self.chunk_by_sliding_window(content, max_size)
        
        else:
            # Default strategy
            max_size = chunking_cfg["default"]["max_chunk_size"]
            return self.chunk_by_sliding_window(content, max_size)
    
    def extract_metadata(
        self,
        file_path: Path,
        chunk: str,
        chunk_idx: int
    ) -> Dict:
        """
        Extract metadata for each chunk.
        
        Metadata includes:
        - file_path: Relative path from source root
        - file_type: Extension without dot
        - module: Top-level folder name
        - chunk_index: Index of chunk within file
        - symbols: Detected class/method/table names
        - chunk_hash: Short hash for uniqueness
        
        Args:
            file_path: Path to source file
            chunk: Chunk content
            chunk_idx: Index of chunk
            
        Returns:
            Metadata dictionary
        """
        try:
            rel_path = str(file_path.relative_to(self.source_path))
        except ValueError:
            rel_path = str(file_path)
        
        # Extract module (top-level folder)
        parts = rel_path.split(os.sep)
        module = parts[0] if parts else "root"
        
        # Detect symbols (class names, methods, tables, etc.)
        symbols = []
        
        # C# symbols
        class_matches = re.findall(r'class\s+(\w+)', chunk)
        method_matches = re.findall(r'\w+\s+(\w+)\s*\(', chunk)
        symbols.extend(class_matches)
        symbols.extend(method_matches[:5])  # Limit methods
        
        # ASPX controls
        control_matches = re.findall(r'<asp:(\w+)', chunk)
        symbols.extend(control_matches[:5])
        
        # SQL objects
        table_matches = re.findall(r'FROM\s+([\w.]+)', chunk, re.IGNORECASE)
        proc_matches = re.findall(
            r'CREATE\s+PROCEDURE\s+([\w.]+)',
            chunk,
            re.IGNORECASE
        )
        symbols.extend(table_matches[:5])
        symbols.extend(proc_matches)
        
        # Remove duplicates and limit
        unique_symbols = list(dict.fromkeys(symbols))[:10]
        
        return {
            "file_path": rel_path,
            "file_type": file_path.suffix.lower().lstrip("."),
            "module": module,
            "chunk_index": chunk_idx,
            "symbols": ", ".join(unique_symbols) if unique_symbols else "",
            "chunk_hash": hashlib.md5(chunk.encode()).hexdigest()[:8],
        }
    


    def index_all(self) -> List[Dict]:
        """
        Crawl source directory and prepare all chunks with metadata.
        NOW ALSO INDEXES STORED PROCEDURES from codebase/schema/stored_procedures/
        
        Returns:
            List of documents: [{chunk_text, metadata}, ...]
        """
        logger.info(f"🔍 Indexing .NET codebase: {self.source_path}")
        
        if not self.source_path.exists():
            raise FileNotFoundError(f"Source path not found: {self.source_path}")
        
        all_documents = []
        file_count = 0
        chunk_count = 0
        secret_count = 0
        
        # ================================================
        # 1. INDEX .NET SOURCE CODE
        # ================================================
        for file_path in self.source_path.rglob("*"):
            if not file_path.is_file():
                continue
            
            if file_path.suffix.lower() not in self.include_exts:
                continue
            
            if self.should_exclude(file_path):
                logger.debug(f"⏭️  Skipped (excluded): {file_path}")
                continue
            
            content = self.read_file_safe(file_path)
            if not content:
                continue
            
            if self.config.get("scan_for_secrets", False):
                secrets = self.scan_for_secrets(content, str(file_path))
                for s in secrets:
                    logger.warning(s)
                    secret_count += 1
            
            chunks = self.chunk_file(file_path, content)
            
            for idx, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue
                
                metadata = self.extract_metadata(file_path, chunk, idx)
                
                all_documents.append({
                    "chunk_text": chunk,
                    "metadata": metadata
                })
                
                chunk_count += 1
            
            file_count += 1
            
            if file_count % 100 == 0:
                logger.info(f"   📄 Processed {file_count} files...")
        
        # ================================================
        # 🆕 2. INDEX STORED PROCEDURES
        # ================================================
        sp_path = self.config.get("stored_procedures_path")
        if sp_path:
            sp_path = Path(sp_path)
            if sp_path.exists():
                logger.info(f"📦 Indexing stored procedures: {sp_path}")
                sp_count = 0
                
                for sp_file in sp_path.rglob("*.sql"):
                    content = self.read_file_safe(sp_file)
                    if not content:
                        continue
                    
                    # Each stored procedure = 1 chunk
                    metadata = {
                        "file_path": f"stored_procedures/{sp_file.name}",
                        "file_type": "sql",
                        "module": "stored_procedures",
                        "chunk_index": 0,
                        "symbols": sp_file.stem,  # Procedure name from filename
                        "chunk_hash": hashlib.md5(content.encode()).hexdigest()[:8],
                    }
                    
                    all_documents.append({
                        "chunk_text": content,
                        "metadata": metadata
                    })
                    
                    sp_count += 1
                
                logger.info(f"✅ Indexed {sp_count} stored procedures")
            else:
                logger.warning(f"⚠️  Stored procedures path not found: {sp_path}")
        
        # ================================================
        # FINAL SUMMARY
        # ================================================
        logger.info(f"✅ Total indexed: {file_count} code files + stored procedures → {chunk_count + len(all_documents) - chunk_count} chunks")
        
        if secret_count > 0:
            logger.warning(f"⚠️  Found {secret_count} potential secrets")
        
        return all_documents
  
        """
        Crawl source directory and prepare all chunks with metadata.
        
        Returns:
            List of documents: [{chunk_text, metadata}, ...]
            
        Raises:
            FileNotFoundError: If source_path doesn't exist
        """
        logger.info(f"🔍 Indexing .NET codebase: {self.source_path}")
        
        if not self.source_path.exists():
            raise FileNotFoundError(f"Source path not found: {self.source_path}")
        
        all_documents = []
        file_count = 0
        chunk_count = 0
        secret_count = 0
        
        # Recursively find all files
        for file_path in self.source_path.rglob("*"):
            # Skip directories
            if not file_path.is_file():
                continue
            
            # Skip files with wrong extension
            if file_path.suffix.lower() not in self.include_exts:
                continue
            
            # Skip excluded files
            if self.should_exclude(file_path):
                logger.debug(f"⏭️  Skipped (excluded): {file_path}")
                continue
            
            # Read file
            content = self.read_file_safe(file_path)
            if not content:
                continue
            
            # Security scan
            if self.config.get("scan_for_secrets", False):
                secrets = self.scan_for_secrets(content, str(file_path))
                for s in secrets:
                    logger.warning(s)
                    secret_count += 1
            
            # Chunk file
            chunks = self.chunk_file(file_path, content)
            
            # Create documents with metadata
            for idx, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue
                
                metadata = self.extract_metadata(file_path, chunk, idx)
                
                all_documents.append({
                    "chunk_text": chunk,
                    "metadata": metadata
                })
                
                chunk_count += 1
            
            file_count += 1
            
            # Progress logging
            if file_count % 100 == 0:
                logger.info(f"   📄 Processed {file_count} files...")
        
        logger.info(f"✅ Indexed {file_count} files → {chunk_count} chunks")
        
        if secret_count > 0:
            logger.warning(f"⚠️  Found {secret_count} potential secrets")
        
        return all_documents