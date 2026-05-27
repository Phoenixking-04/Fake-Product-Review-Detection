"""
Configuration Management
Application settings and environment configuration
"""

import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class DatabaseConfig:
    """Database configuration settings"""
    url: str = "sqlite:///fraud_detection.db"
    echo: bool = False
    pool_size: int = 10
    max_overflow: int = 20

@dataclass
class ModelConfig:
    """Statistical model configuration"""
    max_features: int = 1000
    ngram_range: tuple = (1, 2)
    test_size: float = 0.2
    random_state: int = 42
    model_save_path: str = "models/trained_models.pkl"

@dataclass
class APIConfig:
    """API configuration settings"""
    rate_limit: str = "100 per hour"
    max_content_length: int = 16 * 1024 * 1024  # 16MB
    timeout: int = 30
    cors_enabled: bool = True

@dataclass
class SecurityConfig:
    """Security configuration settings"""
    secret_key: str = os.environ.get('SECRET_KEY', 'dev-key-change-in-production')
    csrf_enabled: bool = True
    session_timeout: int = 3600  # 1 hour

@dataclass
class LoggingConfig:
    """Logging configuration settings"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: str = "logs/app.log"
    max_bytes: int = 10485760  # 10MB
    backup_count: int = 5

class Config:
    """Main application configuration"""
    
    def __init__(self, environment: str = None):
        self.environment = environment or os.environ.get('FLASK_ENV', 'development')
        
        # Initialize configuration sections
        self.database = DatabaseConfig()
        self.model = ModelConfig()
        self.api = APIConfig()
        self.security = SecurityConfig()
        self.logging = LoggingConfig()
        
        # Load environment-specific settings
        self._load_environment_config()
    
    def _load_environment_config(self):
        """Load configuration based on environment"""
        
        if self.environment == 'production':
            self._load_production_config()
        elif self.environment == 'testing':
            self._load_testing_config()
        else:
            self._load_development_config()
    
    def _load_development_config(self):
        """Development environment configuration"""
        self.debug = True
        self.testing = False
        
        # Database
        self.database.url = "sqlite:///dev_fraud_detection.db"
        self.database.echo = True
        
        # Logging
        self.logging.level = "DEBUG"
        self.logging.file_path = "logs/dev_app.log"
        
        # API
        self.api.rate_limit = "200 per hour"
    
    def _load_testing_config(self):
        """Testing environment configuration"""
        self.debug = False
        self.testing = True
        
        # Database
        self.database.url = "sqlite:///:memory:"
        self.database.echo = False
        
        # Model
        self.model.max_features = 100  # Reduced for faster tests
        self.model.test_size = 0.3
        
        # Security
        self.security.csrf_enabled = False
    
    def _load_production_config(self):
        """Production environment configuration"""
        self.debug = False
        self.testing = False
        
        # Database
        self.database.url = os.environ.get('DATABASE_URL', 'sqlite:///prod_fraud_detection.db')
        self.database.echo = False
        
        # Security
        self.security.secret_key = os.environ.get('SECRET_KEY')
        if not self.security.secret_key:
            raise ValueError("SECRET_KEY environment variable must be set in production")
        
        # Logging
        self.logging.level = "WARNING"
        self.logging.file_path = "/var/log/fraud_detection/app.log"
        
        # API
        self.api.rate_limit = "50 per hour"
    
    def get_flask_config(self):
        """Get configuration dictionary for Flask app"""
        return {
            'DEBUG': getattr(self, 'debug', False),
            'TESTING': getattr(self, 'testing', False),
            'SECRET_KEY': self.security.secret_key,
            'MAX_CONTENT_LENGTH': self.api.max_content_length,
            'SQLALCHEMY_DATABASE_URI': self.database.url,
            'SQLALCHEMY_TRACK_MODIFICATIONS': False,
            'SQLALCHEMY_ECHO': self.database.echo,
        }

# Global configuration instance
config = Config()