"""Authentication Service
JWT-based RBAC Implementation
"""

from flask import request, jsonify, current_app
from functools import wraps
import jwt
from datetime import datetime, timedelta
import bcrypt
import os

class AuthenticationService:
    """JWT-based authentication with role-based access control"""
    
    def __init__(self, app=None):
        self.app = app
        self.secret_key = None
        self.users = {}  # In-memory user store (replace with database in production)
        
        if app:
            self.init_app(app)
    
    def init_app(self, app):
        """Initialize authentication service with Flask app"""
        self.app = app
        self.secret_key = app.config.get('SECRET_KEY', 'fraud-detection-secret-key-2025')
        
        # Create default admin user
        self.create_default_users()
    
    def create_default_users(self):
        """Create default system users"""
        # Admin user (using simple password for testing - replace with bcrypt in production)
        try:
            admin_password = bcrypt.hashpw(b'admin123', bcrypt.gensalt()).decode('utf-8')
        except:
            # Fallback for testing without bcrypt
            admin_password = 'admin123_simple_hash'
            
        self.users['admin'] = {
            'username': 'admin',
            'password_hash': admin_password,
            'role': 'admin',
            'email': 'admin@frauddetection.com',
            'created_at': datetime.now().isoformat(),
            'active': True
        }
        
        # Analyst user
        analyst_password = bcrypt.hashpw(b'analyst123', bcrypt.gensalt()).decode('utf-8')
        self.users['analyst'] = {
            'username': 'analyst',
            'password_hash': analyst_password,
            'role': 'analyst',
            'email': 'analyst@frauddetection.com',
            'created_at': datetime.now().isoformat(),
            'active': True
        }
        
        # API user for external systems
        api_password = bcrypt.hashpw(b'api123', bcrypt.gensalt()).decode('utf-8')
        self.users['api_user'] = {
            'username': 'api_user',
            'password_hash': api_password,
            'role': 'api',
            'email': 'api@frauddetection.com',
            'created_at': datetime.now().isoformat(),
            'active': True
        }
    
    def authenticate_user(self, username, password):
        """Authenticate user credentials"""
        if username not in self.users:
            return None
        
        user = self.users[username]
        if not user['active']:
            return None
        
        # Verify password
        if bcrypt.checkpw(password.encode('utf-8'), user['password_hash'].encode('utf-8')):
            return user
        
        return None
    
    def generate_token(self, user):
        """Generate JWT token for authenticated user"""
        payload = {
            'username': user['username'],
            'role': user['role'],
            'exp': datetime.utcnow() + timedelta(hours=24),
            'iat': datetime.utcnow(),
            'iss': 'fraud-detection-system'
        }
        
        token = jwt.encode(payload, self.secret_key, algorithm='HS256')
        return token
    
    def verify_token(self, token):
        """Verify and decode JWT token"""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=['HS256'])
            return payload
        except jwt.ExpiredSignatureError:
            return None
        except jwt.InvalidTokenError:
            return None
    
    def require_auth(self, roles=None):
        """Decorator to require authentication for routes"""
        def decorator(f):
            @wraps(f)
            def decorated_function(*args, **kwargs):
                token = None
                
                # Get token from header
                if 'Authorization' in request.headers:
                    auth_header = request.headers['Authorization']
                    try:
                        token = auth_header.split(" ")[1]  # Bearer <token>
                    except IndexError:
                        return jsonify({'error': 'Invalid token format'}), 401
                
                if not token:
                    return jsonify({'error': 'Token is missing'}), 401
                
                # Verify token
                payload = self.verify_token(token)
                if not payload:
                    return jsonify({'error': 'Token is invalid or expired'}), 401
                
                # Check role authorization
                if roles and payload['role'] not in roles:
                    return jsonify({'error': 'Insufficient permissions'}), 403
                
                # Add user info to request
                request.current_user = payload
                return f(*args, **kwargs)
            
            return decorated_function
        return decorator
    
    def create_user(self, username, password, role, email):
        """Create new user (admin only)"""
        if username in self.users:
            return None
        
        password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
        
        self.users[username] = {
            'username': username,
            'password_hash': password_hash,
            'role': role,
            'email': email,
            'created_at': datetime.now().isoformat(),
            'active': True
        }
        
        return self.users[username]
    
    def get_user_info(self, username):
        """Get user information (without password)"""
        if username not in self.users:
            return None
        
        user = self.users[username].copy()
        del user['password_hash']
        return user
    
    def list_users(self):
        """List all users (admin only)"""
        users = []
        for user in self.users.values():
            user_info = user.copy()
            del user_info['password_hash']
            users.append(user_info)
        return users
    
    def deactivate_user(self, username):
        """Deactivate user account"""
        if username in self.users:
            self.users[username]['active'] = False
            return True
        return False