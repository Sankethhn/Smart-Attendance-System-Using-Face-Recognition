"""
Structured Logging Configuration
Clean output in development, JSON in production
"""

import logging
import sys
import structlog


def configure_logging(debug: bool = False):
    """
    Configure logging for the application
    
    In debug mode: Clean, minimal console output
    In production: JSON structured logs
    """
    # Set base log level
    log_level = logging.INFO
    
    # Configure standard logging - minimal format
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )
    
    # Configure structlog with clean output for dev
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="%H:%M:%S"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            # Clean console output (not JSON)
            structlog.dev.ConsoleRenderer(colors=True)
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    
    # Silence verbose loggers but keep werkzeug INFO for HTTP request logs
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    
    # Keep werkzeug at INFO to show professional HTTP request logs
    werkzeug_logger = logging.getLogger('werkzeug')
    werkzeug_logger.setLevel(logging.INFO)


def get_logger(name: str = None):
    """Get a structured logger instance"""
    return structlog.get_logger(name)

