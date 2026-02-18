"""
Universal Codebase Indexer.
Language-agnostic indexer that supports any project type via configuration profiles.
Crawls, chunks, and prepares source code for vector embedding.

Supported language profiles (via config.yaml):
- Python, Java, React/JS/TS, Go, Rust, PHP, Ruby, C/C++, and more
- Custom profiles via config.yaml

Follows the same patterns as DotNetCodeIndexer but with pluggable strategies.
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


# ================================================
# LANGUAGE PROFILES (Built-in Defaults)
# ================================================
# Each profile defines: extensions, chunking strategies,
# symbol extraction patterns, and exclusion patterns.
# Users can override/extend these via config.yaml.
# ================================================

LANGUAGE_PROFILES = {
    "python": {
        "display_name": "Python",
        "include_extensions": [
            ".py", ".pyx", ".pyi", ".pyw",
            ".sql", ".json", ".yaml", ".yml",
            ".toml", ".cfg", ".ini", ".txt", ".md",
            ".html", ".jinja", ".jinja2",
        ],
        "exclude_patterns": [
            "venv/", "env/", ".venv/", "__pycache__/",
            "*.pyc", "*.pyo", "*.egg-info/",
            "dist/", "build/", ".eggs/",
            "node_modules/", ".tox/", ".mypy_cache/",
            ".pytest_cache/", "*.egg", ".git/",
        ],
        "chunking": {
            "py": {"strategy": "class_function", "max_chunk_size": 2000},
            "sql": {"strategy": "procedure", "max_chunk_size": 3000},
            "html": {"strategy": "sliding_window", "max_chunk_size": 1500},
            "jinja": {"strategy": "sliding_window", "max_chunk_size": 1500},
            "jinja2": {"strategy": "sliding_window", "max_chunk_size": 1500},
            "default": {"strategy": "sliding_window", "max_chunk_size": 1000},
        },
        "symbol_patterns": {
            "classes": [r'class\s+(\w+)'],
            "functions": [r'def\s+(\w+)\s*\(', r'async\s+def\s+(\w+)\s*\('],
            "decorators": [r'@(\w+)'],
            "imports": [r'from\s+([\w.]+)\s+import', r'import\s+([\w.]+)'],
        },
    },

    "java": {
        "display_name": "Java",
        "include_extensions": [
            ".java", ".xml", ".properties", ".yaml", ".yml",
            ".json", ".sql", ".jsp", ".html", ".gradle",
            ".kt", ".kts",
        ],
        "exclude_patterns": [
            "target/", "build/", ".gradle/", ".idea/",
            "*.class", "*.jar", "*.war", "*.ear",
            "node_modules/", ".git/", "bin/",
            "out/", "*.iml",
        ],
        "chunking": {
            "java": {"strategy": "class_method", "max_chunk_size": 2000},
            "kt": {"strategy": "class_method", "max_chunk_size": 2000},
            "xml": {"strategy": "sliding_window", "max_chunk_size": 1500},
            "sql": {"strategy": "procedure", "max_chunk_size": 3000},
            "jsp": {"strategy": "sliding_window", "max_chunk_size": 1500},
            "default": {"strategy": "sliding_window", "max_chunk_size": 1000},
        },
        "symbol_patterns": {
            "classes": [r'class\s+(\w+)', r'interface\s+(\w+)', r'enum\s+(\w+)'],
            "functions": [
                r'(?:public|private|protected)\s+\w+\s+(\w+)\s*\(',
                r'(?:public|private|protected)\s+static\s+\w+\s+(\w+)\s*\(',
            ],
            "annotations": [r'@(\w+)'],
            "imports": [r'import\s+([\w.]+)'],
        },
    },

    "react": {
        "display_name": "React / JavaScript / TypeScript",
        "include_extensions": [
            ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
            ".css", ".scss", ".sass", ".less",
            ".html", ".json", ".md", ".mdx",
            ".graphql", ".gql", ".sql",
            ".env.example",
        ],
        "exclude_patterns": [
            "node_modules/", "dist/", "build/", ".next/",
            "coverage/", ".cache/", ".turbo/",
            "*.min.js", "*.min.css", "*.map",
            "*.chunk.js", "*.bundle.js",
            ".git/", "package-lock.json", "yarn.lock",
            "pnpm-lock.yaml",
        ],
        "chunking": {
            "js": {"strategy": "function_component", "max_chunk_size": 1500},
            "jsx": {"strategy": "function_component", "max_chunk_size": 1500},
            "ts": {"strategy": "function_component", "max_chunk_size": 1500},
            "tsx": {"strategy": "function_component", "max_chunk_size": 1500},
            "css": {"strategy": "sliding_window", "max_chunk_size": 1000},
            "scss": {"strategy": "sliding_window", "max_chunk_size": 1000},
            "sql": {"strategy": "procedure", "max_chunk_size": 3000},
            "default": {"strategy": "sliding_window", "max_chunk_size": 1000},
        },
        "symbol_patterns": {
            "classes": [r'class\s+(\w+)', r'interface\s+(\w+)'],
            "functions": [
                r'function\s+(\w+)\s*\(',
                r'const\s+(\w+)\s*=\s*(?:async\s*)?\(',
                r'const\s+(\w+)\s*=\s*(?:async\s*)?(?:\w+\s*)?=>\s*',
                r'export\s+(?:default\s+)?function\s+(\w+)',
                r'export\s+const\s+(\w+)',
            ],
            "components": [
                r'(?:function|const)\s+([A-Z]\w+)',
            ],
            "hooks": [
                r'(?:const|let)\s+\[(\w+)',
                r'use(\w+)\s*\(',
            ],
            "imports": [
                r'import\s+.*\s+from\s+["\']([^"\']+)["\']',
                r'require\s*\(\s*["\']([^"\']+)["\']\s*\)',
            ],
        },
    },

    "go": {
        "display_name": "Go",
        "include_extensions": [
            ".go", ".sql", ".json", ".yaml", ".yml",
            ".toml", ".html", ".tmpl", ".md",
        ],
        "exclude_patterns": [
            "vendor/", ".git/", "bin/",
            "*.test.go", "testdata/",
        ],
        "chunking": {
            "go": {"strategy": "function_block", "max_chunk_size": 2000},
            "sql": {"strategy": "procedure", "max_chunk_size": 3000},
            "default": {"strategy": "sliding_window", "max_chunk_size": 1000},
        },
        "symbol_patterns": {
            "classes": [r'type\s+(\w+)\s+struct', r'type\s+(\w+)\s+interface'],
            "functions": [r'func\s+(\w+)\s*\(', r'func\s+\(\w+\s+\*?\w+\)\s+(\w+)\s*\('],
            "imports": [r'"([\w./]+)"'],
        },
    },

    "rust": {
        "display_name": "Rust",
        "include_extensions": [
            ".rs", ".toml", ".sql", ".json", ".yaml", ".yml", ".md",
        ],
        "exclude_patterns": [
            "target/", ".git/", "*.rlib",
        ],
        "chunking": {
            "rs": {"strategy": "function_block", "max_chunk_size": 2000},
            "sql": {"strategy": "procedure", "max_chunk_size": 3000},
            "default": {"strategy": "sliding_window", "max_chunk_size": 1000},
        },
        "symbol_patterns": {
            "classes": [r'struct\s+(\w+)', r'enum\s+(\w+)', r'trait\s+(\w+)'],
            "functions": [
                r'fn\s+(\w+)\s*[\(<]',
                r'pub\s+fn\s+(\w+)\s*[\(<]',
                r'pub\s+async\s+fn\s+(\w+)\s*[\(<]',
            ],
            "imports": [r'use\s+([\w:]+)'],
        },
    },

    "php": {
        "display_name": "PHP",
        "include_extensions": [
            ".php", ".blade.php", ".sql", ".json",
            ".yaml", ".yml", ".xml", ".html",
            ".css", ".js", ".env.example", ".md",
        ],
        "exclude_patterns": [
            "vendor/", "node_modules/", "storage/",
            ".git/", "*.cache", "bootstrap/cache/",
        ],
        "chunking": {
            "php": {"strategy": "class_method", "max_chunk_size": 2000},
            "sql": {"strategy": "procedure", "max_chunk_size": 3000},
            "js": {"strategy": "function_component", "max_chunk_size": 1500},
            "default": {"strategy": "sliding_window", "max_chunk_size": 1000},
        },
        "symbol_patterns": {
            "classes": [r'class\s+(\w+)', r'interface\s+(\w+)', r'trait\s+(\w+)'],
            "functions": [
                r'function\s+(\w+)\s*\(',
                r'(?:public|private|protected)\s+function\s+(\w+)\s*\(',
            ],
            "imports": [r'use\s+([\w\\\\]+)'],
        },
    },

    "ruby": {
        "display_name": "Ruby",
        "include_extensions": [
            ".rb", ".erb", ".rake", ".gemspec",
            ".sql", ".json", ".yaml", ".yml",
            ".html", ".haml", ".slim", ".md",
        ],
        "exclude_patterns": [
            "vendor/", "node_modules/", "tmp/",
            "log/", ".git/", "*.gem",
        ],
        "chunking": {
            "rb": {"strategy": "class_method", "max_chunk_size": 2000},
            "erb": {"strategy": "sliding_window", "max_chunk_size": 1500},
            "sql": {"strategy": "procedure", "max_chunk_size": 3000},
            "default": {"strategy": "sliding_window", "max_chunk_size": 1000},
        },
        "symbol_patterns": {
            "classes": [r'class\s+(\w+)', r'module\s+(\w+)'],
            "functions": [r'def\s+(\w+)'],
            "imports": [r'require\s+["\']([^"\']+)["\']'],
        },
    },

    "cpp": {
        "display_name": "C / C++",
        "include_extensions": [
            ".c", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".hxx",
            ".cmake", ".sql", ".json", ".yaml", ".yml", ".md",
        ],
        "exclude_patterns": [
            "build/", "cmake-build-*/", ".git/",
            "*.o", "*.obj", "*.a", "*.lib",
            "*.so", "*.dll", "*.exe",
        ],
        "chunking": {
            "c": {"strategy": "function_block", "max_chunk_size": 2000},
            "cpp": {"strategy": "class_method", "max_chunk_size": 2000},
            "cc": {"strategy": "class_method", "max_chunk_size": 2000},
            "h": {"strategy": "class_method", "max_chunk_size": 2000},
            "hpp": {"strategy": "class_method", "max_chunk_size": 2000},
            "sql": {"strategy": "procedure", "max_chunk_size": 3000},
            "default": {"strategy": "sliding_window", "max_chunk_size": 1000},
        },
        "symbol_patterns": {
            "classes": [r'class\s+(\w+)', r'struct\s+(\w+)', r'enum\s+(\w+)'],
            "functions": [
                r'(?:\w+\s+)+(\w+)\s*\([^)]*\)\s*\{',
                r'(?:void|int|float|double|char|bool|auto)\s+(\w+)\s*\(',
            ],
            "imports": [r'#include\s+[<"]([\w./]+)[>"]'],
        },
    },

    "flutter": {
        "display_name": "Flutter / Dart",
        "include_extensions": [
            ".dart", ".yaml", ".yml", ".json",
            ".sql", ".md", ".html",
        ],
        "exclude_patterns": [
            "build/", ".dart_tool/", ".git/",
            ".flutter-plugins", "*.g.dart",
            "*.freezed.dart",
        ],
        "chunking": {
            "dart": {"strategy": "class_method", "max_chunk_size": 2000},
            "sql": {"strategy": "procedure", "max_chunk_size": 3000},
            "default": {"strategy": "sliding_window", "max_chunk_size": 1000},
        },
        "symbol_patterns": {
            "classes": [r'class\s+(\w+)', r'enum\s+(\w+)', r'mixin\s+(\w+)'],
            "functions": [
                r'(?:void|Future|Stream|String|int|double|bool|Widget)\s+(\w+)\s*\(',
                r'(?:static\s+)?\w+\s+(\w+)\s*\(',
            ],
            "imports": [r"import\s+'([^']+)'"],
        },
    },
}


class UniversalCodeIndexer:
    """
    Language-agnostic codebase indexer.
    
    Features:
    - Pluggable language profiles (Python, Java, React, Go, Rust, etc.)
    - File-type aware chunking strategies
    - Metadata extraction (symbols, modules, file paths)
    - Security scanning (secrets detection)
    - Encoding detection
    - Gitignore-style exclusion patterns
    - Custom profile support via config.yaml
    
    Usage:
        indexer = UniversalCodeIndexer(
            source_path="./my_project",
            config=cfg.universal_rag,
            language="python"
        )
        documents = indexer.index_all()
    """

    def __init__(self, source_path: str, config: dict, language: str):
        """
        Initialize universal indexer.
        
        Args:
            source_path: Path to project source folder
            config: Universal RAG configuration dict from config.yaml
            language: Language profile key (e.g., "python", "java", "react")
        """
        self.source_path = Path(source_path)
        self.config = config
        self.language = language.lower()

        # ================================================
        # 1. Load language profile (built-in + config overrides)
        # ================================================
        if self.language not in LANGUAGE_PROFILES:
            # Check if user defined a custom profile in config
            custom_profiles = config.get("custom_profiles", {})
            if self.language in custom_profiles:
                self.profile = custom_profiles[self.language]
                logger.info(f"📦 Using custom profile: {self.language}")
            else:
                available = list(LANGUAGE_PROFILES.keys())
                raise ValueError(
                    f"Unknown language profile: '{self.language}'. "
                    f"Available: {available}. "
                    f"Or define a custom profile in config.yaml under 'custom_profiles'."
                )
        else:
            self.profile = LANGUAGE_PROFILES[self.language].copy()
            logger.info(f"📦 Using built-in profile: {self.profile['display_name']}")

        # ================================================
        # 2. Apply config overrides (user can extend defaults)
        # ================================================
        config_overrides = config.get("profile_overrides", {}).get(self.language, {})

        if "include_extensions" in config_overrides:
            extra_exts = config_overrides["include_extensions"]
            self.profile["include_extensions"] = list(
                set(self.profile.get("include_extensions", []) + extra_exts)
            )

        if "exclude_patterns" in config_overrides:
            extra_excludes = config_overrides["exclude_patterns"]
            self.profile["exclude_patterns"] = list(
                set(self.profile.get("exclude_patterns", []) + extra_excludes)
            )

        if "chunking" in config_overrides:
            for ext, cfg_val in config_overrides["chunking"].items():
                self.profile.setdefault("chunking", {})[ext] = cfg_val

        # ================================================
        # 3. Set working attributes
        # ================================================
        self.include_exts = set(self.profile["include_extensions"])
        self.exclude_patterns = self.profile["exclude_patterns"]
        self.chunking_cfg = self.profile.get("chunking", {})
        self.symbol_patterns = self.profile.get("symbol_patterns", {})

        # Security: patterns for detecting secrets
        self.secret_patterns = [
            re.compile(r'password\s*=\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'connectionstring\s*=\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'api[_-]?key\s*[=:]\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'secret\s*[=:]\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'token\s*[=:]\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'AWS_SECRET_ACCESS_KEY\s*[=:]\s*["\'].+["\']', re.IGNORECASE),
            re.compile(r'PRIVATE_KEY\s*[=:]\s*["\'].+["\']', re.IGNORECASE),
        ]

    # ================================================
    # FILE EXCLUSION
    # ================================================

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
                # Also check filename only
                if fnmatch.fnmatch(file_path.name, pattern):
                    return True
            elif rel_path.endswith(pattern):
                return True

        return False

    # ================================================
    # SECURITY SCANNING
    # ================================================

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
                for match in matches[:3]:
                    findings.append(
                        f"⚠️  Potential secret in {file_path}: {match[:50]}..."
                    )
        return findings

    # ================================================
    # ENCODING DETECTION
    # ================================================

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
                result = chardet.detect(f.read(10000))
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

    # ================================================
    # CHUNKING STRATEGIES
    # ================================================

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

            if start >= len(content):
                break

        return chunks

    def chunk_by_class_method(self, content: str, max_size: int = 2000) -> List[str]:
        """
        Split code by class/method boundaries.
        Works for: Java, C#, PHP, Ruby, Dart, C++, Kotlin.
        
        Strategy:
        1. Find all class declarations
        2. If class is small enough, keep it whole
        3. If class is too large, split by methods
        
        Args:
            content: Source code
            max_size: Maximum chunk size in characters
            
        Returns:
            List of code chunks
        """
        chunks = []

        # Universal class pattern
        class_pattern = re.compile(
            r'(?:public|private|protected|internal|abstract|final|static|open)?\s*'
            r'(?:class|interface|struct|enum|trait|module|mixin)\s+\w+',
            re.MULTILINE
        )
        class_matches = list(class_pattern.finditer(content))

        if not class_matches:
            return self.chunk_by_sliding_window(content, max_size)

        for i, match in enumerate(class_matches):
            start = match.start()
            end = class_matches[i + 1].start() if i + 1 < len(class_matches) else len(content)
            class_code = content[start:end]

            if len(class_code) > max_size:
                # Split by methods
                method_pattern = re.compile(
                    r'(?:public|private|protected|internal|static|abstract|override|virtual|async|synchronized)?\s*'
                    r'(?:\w+\s+)+(\w+)\s*\(',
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
                    chunks.append(class_code)
            else:
                chunks.append(class_code)

        return [c for c in chunks if c.strip()]

    def chunk_by_class_function(self, content: str, max_size: int = 2000) -> List[str]:
        """
        Split Python code by class/function boundaries.
        
        Strategy:
        1. Find all top-level class and function declarations
        2. Extract each as a chunk
        3. Fallback to sliding window if none found
        
        Args:
            content: Python source code
            max_size: Maximum chunk size
            
        Returns:
            List of code chunks
        """
        chunks = []

        # Find top-level classes and functions (no indentation)
        block_pattern = re.compile(
            r'^(class\s+\w+|(?:async\s+)?def\s+\w+)',
            re.MULTILINE
        )
        block_matches = list(block_pattern.finditer(content))

        if not block_matches:
            return self.chunk_by_sliding_window(content, max_size)

        # Add any content before first block (imports, module docstrings)
        if block_matches[0].start() > 0:
            preamble = content[:block_matches[0].start()].strip()
            if preamble and len(preamble) > 50:
                chunks.append(preamble)

        for i, match in enumerate(block_matches):
            start = match.start()
            end = block_matches[i + 1].start() if i + 1 < len(block_matches) else len(content)
            block_code = content[start:end].strip()

            if len(block_code) > max_size:
                # Split large classes by their methods
                inner_pattern = re.compile(
                    r'^\s+(?:async\s+)?def\s+\w+',
                    re.MULTILINE
                )
                inner_matches = list(inner_pattern.finditer(block_code))

                if inner_matches:
                    # Add class header + first part
                    for j, m in enumerate(inner_matches):
                        m_start = m.start()
                        m_end = inner_matches[j + 1].start() if j + 1 < len(inner_matches) else len(block_code)
                        method_chunk = block_code[m_start:m_end].strip()
                        if method_chunk:
                            chunks.append(method_chunk)
                else:
                    # Fallback: sliding window within the block
                    chunks.extend(self.chunk_by_sliding_window(block_code, max_size))
            else:
                chunks.append(block_code)

        return [c for c in chunks if c.strip()]

    def chunk_by_function_component(self, content: str, max_size: int = 1500) -> List[str]:
        """
        Split JS/TS/JSX/TSX by function/component boundaries.
        
        Strategy:
        1. Find exported functions, components, arrow functions
        2. Extract each as a chunk
        
        Args:
            content: JavaScript/TypeScript source code
            max_size: Maximum chunk size
            
        Returns:
            List of code chunks
        """
        chunks = []

        # Find top-level declarations
        block_pattern = re.compile(
            r'^(?:export\s+(?:default\s+)?)?'
            r'(?:function\s+\w+|const\s+\w+\s*=|class\s+\w+|interface\s+\w+|type\s+\w+)',
            re.MULTILINE
        )
        block_matches = list(block_pattern.finditer(content))

        if not block_matches:
            return self.chunk_by_sliding_window(content, max_size)

        # Add imports/preamble before first block
        if block_matches[0].start() > 0:
            preamble = content[:block_matches[0].start()].strip()
            if preamble and len(preamble) > 50:
                chunks.append(preamble)

        for i, match in enumerate(block_matches):
            start = match.start()
            end = block_matches[i + 1].start() if i + 1 < len(block_matches) else len(content)
            block_code = content[start:end].strip()

            if len(block_code) > max_size:
                chunks.extend(self.chunk_by_sliding_window(block_code, max_size))
            else:
                chunks.append(block_code)

        return [c for c in chunks if c.strip()]

    def chunk_by_function_block(self, content: str, max_size: int = 2000) -> List[str]:
        """
        Split Go/Rust code by function boundaries.
        
        Strategy:
        1. Find all function declarations (func/fn)
        2. Extract each as a chunk
        
        Args:
            content: Go or Rust source code
            max_size: Maximum chunk size
            
        Returns:
            List of code chunks
        """
        chunks = []

        # Go: func ..., Rust: fn ..., pub fn ...
        block_pattern = re.compile(
            r'^(?:pub\s+)?(?:async\s+)?(?:func|fn)\s+',
            re.MULTILINE
        )
        block_matches = list(block_pattern.finditer(content))

        if not block_matches:
            return self.chunk_by_sliding_window(content, max_size)

        # Add preamble (package, imports, type definitions)
        if block_matches[0].start() > 0:
            preamble = content[:block_matches[0].start()].strip()
            if preamble and len(preamble) > 50:
                chunks.append(preamble)

        for i, match in enumerate(block_matches):
            start = match.start()
            end = block_matches[i + 1].start() if i + 1 < len(block_matches) else len(content)
            block_code = content[start:end].strip()

            if len(block_code) > max_size:
                chunks.extend(self.chunk_by_sliding_window(block_code, max_size))
            else:
                chunks.append(block_code)

        return [c for c in chunks if c.strip()]

    def chunk_sql(self, content: str, max_size: int = 3000) -> List[str]:
        """
        Split SQL by stored procedures/functions.
        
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
            return self.chunk_by_sliding_window(content, max_size)

        return chunks

    # ================================================
    # CHUNKING ROUTER
    # ================================================

    def chunk_file(self, file_path: Path, content: str) -> List[str]:
        """
        Route to appropriate chunking strategy based on file type and profile.
        
        Args:
            file_path: Path to file
            content: File content
            
        Returns:
            List of chunks
        """
        ext = file_path.suffix.lower().lstrip(".")
        chunk_cfg = self.chunking_cfg.get(ext, self.chunking_cfg.get("default", {}))

        strategy = chunk_cfg.get("strategy", "sliding_window")
        max_size = chunk_cfg.get("max_chunk_size", 1000)

        # Route to strategy
        strategy_map = {
            "sliding_window": self.chunk_by_sliding_window,
            "class_method": self.chunk_by_class_method,
            "class_function": self.chunk_by_class_function,
            "function_component": self.chunk_by_function_component,
            "function_block": self.chunk_by_function_block,
            "procedure": self.chunk_sql,
        }

        chunker = strategy_map.get(strategy, self.chunk_by_sliding_window)

        return chunker(content, max_size)

    # ================================================
    # METADATA EXTRACTION
    # ================================================

    def extract_metadata(
        self,
        file_path: Path,
        chunk: str,
        chunk_idx: int
    ) -> Dict:
        """
        Extract metadata for each chunk using language-aware symbol patterns.
        
        Metadata includes:
        - file_path: Relative path from source root
        - file_type: Extension without dot
        - module: Top-level folder name
        - language: Language profile name
        - chunk_index: Index of chunk within file
        - symbols: Detected class/method/function names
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

        # ================================================
        # Extract symbols using language-specific patterns
        # ================================================
        symbols = []

        for category, patterns in self.symbol_patterns.items():
            for pattern_str in patterns:
                try:
                    matches = re.findall(pattern_str, chunk)
                    symbols.extend(matches[:5])  # Limit per pattern
                except re.error:
                    pass

        # SQL symbols (universal - always useful)
        table_matches = re.findall(r'FROM\s+([\w.]+)', chunk, re.IGNORECASE)
        symbols.extend(table_matches[:5])

        # Remove duplicates and limit
        unique_symbols = list(dict.fromkeys(symbols))[:10]

        return {
            "file_path": rel_path,
            "file_type": file_path.suffix.lower().lstrip("."),
            "module": module,
            "language": self.language,
            "chunk_index": chunk_idx,
            "symbols": ", ".join(unique_symbols) if unique_symbols else "",
            "chunk_hash": hashlib.md5(chunk.encode()).hexdigest()[:8],
        }

    # ================================================
    # MAIN INDEXING PIPELINE
    # ================================================

    def index_all(self) -> List[Dict]:
        """
        Crawl source directory and prepare all chunks with metadata.
        Also indexes any extra paths configured (e.g., SQL scripts, docs).
        
        Returns:
            List of documents: [{chunk_text, metadata}, ...]
            
        Raises:
            FileNotFoundError: If source_path doesn't exist
        """
        profile_name = self.profile.get("display_name", self.language)
        logger.info(f"🔍 Indexing {profile_name} codebase: {self.source_path}")

        if not self.source_path.exists():
            raise FileNotFoundError(f"Source path not found: {self.source_path}")

        all_documents = []
        file_count = 0
        chunk_count = 0
        secret_count = 0

        # ================================================
        # 1. INDEX SOURCE CODE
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

            if file_count % 100 == 0:
                logger.info(f"   📄 Processed {file_count} files...")

        # ================================================
        # 2. INDEX EXTRA PATHS (SQL scripts, docs, etc.)
        # ================================================
        extra_paths = self.config.get("extra_index_paths", [])
        for extra_cfg in extra_paths:
            extra_path = Path(extra_cfg["path"])
            extra_exts = set(extra_cfg.get("extensions", [".sql", ".md", ".txt"]))
            extra_label = extra_cfg.get("label", extra_path.name)

            if not extra_path.exists():
                logger.warning(f"⚠️  Extra path not found: {extra_path}")
                continue

            logger.info(f"📦 Indexing extra path: {extra_path} ({extra_label})")
            extra_count = 0

            for extra_file in extra_path.rglob("*"):
                if not extra_file.is_file():
                    continue
                if extra_file.suffix.lower() not in extra_exts:
                    continue

                content = self.read_file_safe(extra_file)
                if not content:
                    continue

                # Each file = 1 chunk (or chunked if large)
                if len(content) > 3000:
                    file_chunks = self.chunk_by_sliding_window(content, 2000)
                else:
                    file_chunks = [content]

                for idx, chunk_text in enumerate(file_chunks):
                    metadata = {
                        "file_path": f"{extra_label}/{extra_file.name}",
                        "file_type": extra_file.suffix.lower().lstrip("."),
                        "module": extra_label,
                        "language": self.language,
                        "chunk_index": idx,
                        "symbols": extra_file.stem,
                        "chunk_hash": hashlib.md5(chunk_text.encode()).hexdigest()[:8],
                    }

                    all_documents.append({
                        "chunk_text": chunk_text,
                        "metadata": metadata
                    })

                    extra_count += 1

            logger.info(f"✅ Indexed {extra_count} chunks from {extra_label}")

        # ================================================
        # FINAL SUMMARY
        # ================================================
        total_chunks = len(all_documents)
        logger.info(
            f"✅ {profile_name}: Indexed {file_count} files → {total_chunks} chunks"
        )

        if secret_count > 0:
            logger.warning(f"⚠️  Found {secret_count} potential secrets")

        return all_documents