from flask import Blueprint, render_template, redirect, url_for, request, flash, jsonify
from flask_login import login_user, logout_user, login_required, current_user
from werkzeug.security import check_password_hash, generate_password_hash
from models import User, AuditLog
from extensions import db

auth_bp = Blueprint('auth', __name__)


def get_client_ip():
    """Get client IP address, handling proxies"""
    if request.headers.get('X-Forwarded-For'):
        return request.headers.get('X-Forwarded-For').split(',')[0].strip()
    return request.remote_addr


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        # Check if user must change password
        if hasattr(current_user, 'must_change_password') and current_user.must_change_password:
            return redirect(url_for('auth.change_password'))
        return redirect_to_dashboard(current_user.role)
            
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        remember_me = request.form.get('remember_me') == 'on'
        
        if not username or not password:
            flash('Please enter both username and password', 'warning')
            return render_template('login.html')
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            # Login with Remember Me option
            login_user(user, remember=remember_me)
            
            # Audit log for successful login
            AuditLog.log(
                action='LOGIN',
                user=user,
                details=f'Successful login. Remember Me: {remember_me}',
                ip_address=get_client_ip(),
                user_agent=request.headers.get('User-Agent', '')[:200]
            )
            db.session.commit()
            
            # Check if user must change password on first login
            if hasattr(user, 'must_change_password') and user.must_change_password:
                flash('Please change your password before continuing', 'info')
                return redirect(url_for('auth.change_password'))
            
            flash(f'Welcome back, {user.username}!', 'success')
            return redirect_to_dashboard(user.role)
        else:
            # Audit log for failed login attempt
            AuditLog.log(
                action='LOGIN_FAILED',
                user=None,
                details=f'Failed login attempt for username: {username}',
                ip_address=get_client_ip(),
                user_agent=request.headers.get('User-Agent', '')[:200]
            )
            db.session.commit()
            flash('Invalid username or password', 'danger')
            
    return render_template('login.html')


def redirect_to_dashboard(role):
    """Helper function to redirect user to appropriate dashboard"""
    if role == 'admin':
        return redirect(url_for('admin.dashboard'))
    elif role == 'teacher':
        return redirect(url_for('teacher.dashboard'))
    elif role == 'student':
        return redirect(url_for('student.dashboard'))
    return redirect(url_for('auth.login'))


@auth_bp.route('/change_password', methods=['GET', 'POST'])
@login_required
def change_password():
    if request.method == 'POST':
        current_pw = request.form.get('current_password', '')
        new_pw = request.form.get('new_password', '')
        confirm_pw = request.form.get('confirm_password', '')
        
        # Validate current password
        if not check_password_hash(current_user.password_hash, current_pw):
            flash('Current password is incorrect', 'danger')
            return render_template('change_password.html')
        
        # Validate new password length
        if len(new_pw) < 8:
            flash('New password must be at least 8 characters long', 'danger')
            return render_template('change_password.html')
        
        # Validate passwords match
        if new_pw != confirm_pw:
            flash('New passwords do not match', 'danger')
            return render_template('change_password.html')
        
        # Check password strength (at least 1 number, 1 letter)
        has_letter = any(c.isalpha() for c in new_pw)
        has_number = any(c.isdigit() for c in new_pw)
        if not (has_letter and has_number):
            flash('Password must contain at least one letter and one number', 'danger')
            return render_template('change_password.html')
        
        # Update password
        current_user.password_hash = generate_password_hash(new_pw)
        if hasattr(current_user, 'must_change_password'):
            current_user.must_change_password = False
        
        # Audit log
        AuditLog.log(
            action='PASSWORD_CHANGED',
            user=current_user,
            details='Password changed successfully',
            ip_address=get_client_ip()
        )
        db.session.commit()
        
        flash('Password changed successfully!', 'success')
        return redirect_to_dashboard(current_user.role)
    
    return render_template('change_password.html')


@auth_bp.route('/logout')
@login_required
def logout():
    # Audit log before logout
    AuditLog.log(
        action='LOGOUT',
        user=current_user,
        details='User logged out',
        ip_address=get_client_ip()
    )
    db.session.commit()
    
    logout_user()
    flash('You have been logged out', 'info')
    return redirect(url_for('auth.login'))
