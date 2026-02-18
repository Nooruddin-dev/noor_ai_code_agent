"""
Formatting utilities for AI SQL + .NET RAG Agent.
Handles data formatting, table rendering, and data presentation.
"""
from typing import Any, Optional
import pandas as pd


def to_markdown(
    df: Any,
    max_rows: int = 50,
    show_footer: bool = True
) -> str:
    """
    Convert DataFrame to markdown table with smart truncation.
    
    Args:
        df: pandas DataFrame (or None/invalid type)
        max_rows: Maximum number of rows to display (0 = unlimited)
        show_footer: Whether to show truncation footer
        
    Returns:
        Markdown-formatted table string
        
    Examples:
        >>> to_markdown(df)  # Default: max 50 rows
        >>> to_markdown(df, max_rows=100)  # Custom limit
        >>> to_markdown(df, max_rows=0)  # No limit
    """
    # Handle None/null input
    if df is None:
        return "**No data available**"
    
    # Type validation
    if not isinstance(df, pd.DataFrame):
        return f"**Invalid data type:** {type(df).__name__}"
    
    # Empty DataFrame check
    if df.empty:
        return "**Empty result set**"
    
    try:
        # Apply row truncation if needed
        total_rows = len(df)
        footer = ""
        
        if max_rows > 0 and total_rows > max_rows:
            df_display = df.head(max_rows)
            if show_footer:
                footer = f"\n\n> 📊 Showing first **{max_rows}** of **{total_rows:,}** rows."
        else:
            df_display = df
        
        # Convert to markdown
        markdown = df_display.to_markdown(index=False)
        
        return markdown + footer
        
    except Exception as e:
        return f"**Error formatting table:** {str(e)}"


def truncate_text(
    text: str,
    max_length: int = 500,
    suffix: str = "..."
) -> str:
    """
    Truncate text to maximum length with smart suffix.
    
    Args:
        text: Input text to truncate
        max_length: Maximum character length
        suffix: String to append when truncated
        
    Returns:
        Truncated text with suffix (if applicable)
        
    Examples:
        >>> truncate_text("Long text...", max_length=10)
        'Long te...'
    """
    if not text:
        return ""
    
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted string with appropriate unit
        
    Examples:
        >>> format_file_size(1536)
        '1.5 KB'
        >>> format_file_size(1048576)
        '1.0 MB'
    """
    if size_bytes < 0:
        return "0 B"
    
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    
    return f"{size_bytes:.1f} PB"


def format_sql_query(query: str, indent: int = 2) -> str:
    """
    Format SQL query for better readability.
    
    Args:
        query: SQL query string
        indent: Number of spaces for indentation
        
    Returns:
        Formatted SQL query
    """
    if not query:
        return ""
    
    # Basic formatting (add sqlparse for production!)
    keywords = ['SELECT', 'FROM', 'WHERE', 'JOIN', 'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT']
    formatted = query
    
    for keyword in keywords:
        formatted = formatted.replace(f' {keyword} ', f'\n{keyword} ')
    
    return formatted.strip()