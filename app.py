from flask import Flask, render_template, redirect, url_for
from extensions import db, login_manager
from models import User
from werkzeug.security import generate_password_hash
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_caching import Cache
import os
import secrets

# Initialize CSRF protection globally
csrf = CSRFProtect()

# Initialize rate limiter globally
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"],
    storage_uri="memory://"
)

# Initialize cache globally (can be upgraded to Redis)
cache = Cache()

def create_app():
    app = Flask(__name__)
    
    # ============================================================================
    # SECURITY CONFIGURATION
    # ============================================================================
    
    # SECRET_KEY: Use environment variable, fallback to secure random key
    # For production, set: export SECRET_KEY="your-secure-random-key-here"
    app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
    
    # Database
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///attenface.db'
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    
    # CSRF Settings
    app.config['WTF_CSRF_ENABLED'] = True
    app.config['WTF_CSRF_TIME_LIMIT'] = 3600  # Token valid for 1 hour
    
    # ============================================================================
    # CACHING CONFIGURATION
    # ============================================================================
    # For production with Redis: CACHE_TYPE='redis', CACHE_REDIS_URL='redis://localhost:6379/0'
    
    app.config['CACHE_TYPE'] = 'SimpleCache'  # In-memory cache (upgrade to Redis in production)
    app.config['CACHE_DEFAULT_TIMEOUT'] = 300  # 5 minutes default
    
    # ============================================================================
    # INITIALIZE EXTENSIONS
    # ============================================================================
    
    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)
    limiter.init_app(app)
    cache.init_app(app)
    
    # Initialize structured logging
    from utils.logging_config import configure_logging
    configure_logging(debug=app.debug)
    
    # ============================================================================
    # REGISTER BLUEPRINTS
    # ============================================================================
    
    from routes.auth import auth_bp
    from routes.admin import admin_bp
    from routes.teacher import teacher_bp
    from routes.student import student_bp
    
    app.register_blueprint(auth_bp, url_prefix='/auth')
    app.register_blueprint(admin_bp, url_prefix='/admin')
    app.register_blueprint(teacher_bp, url_prefix='/teacher')
    app.register_blueprint(student_bp, url_prefix='/student')

    @app.route('/')
    def index():
        return redirect(url_for('auth.login'))

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    # ============================================================================
    # DATABASE INITIALIZATION & SEED DATA
    # ============================================================================
    
    with app.app_context():
        db.create_all()
        if not User.query.filter_by(username='admin').first():
            admin = User(username='admin', password_hash=generate_password_hash('admin123'), role='admin')
            db.session.add(admin)
        if not User.query.filter_by(username='teacher').first():
            teacher = User(username='teacher', password_hash=generate_password_hash('teacher123'), role='teacher')
            db.session.add(teacher)
        db.session.commit()
        
        # Ensure uploads directory exists
        if not os.path.exists('uploads'):
            os.makedirs('uploads')
        
        # Preload FAISS index with existing students (only in main process)
        if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
            try:
                from models import Student
                from utils.vector_store import rebuild_index
                students = Student.query.filter(Student.embedding != None).all()
                if students:
                    count = rebuild_index(students)
                    print(f"✓ FAISS index preloaded with {count} students")
            except Exception as e:
                print(f"⚠ FAISS preload skipped: {e}")

    return app

if __name__ == '__main__':
    app = create_app()
    # Only print URL in reloader subprocess (runs second)
    if os.environ.get('WERKZEUG_RUN_MAIN') == 'true':
        print(" * Running on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True)
