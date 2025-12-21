from flask import Blueprint, render_template, request, jsonify, redirect, url_for, flash, send_file
from flask_login import login_required, current_user
from extensions import db
from models import Student, User, Attendance, Session, AuditLog, Subject, TimeSlot, TimetableEntry
from werkzeug.security import generate_password_hash
from sqlalchemy import func, desc
from sqlalchemy.orm import joinedload
import os
import base64
import json
import csv
import io
import shutil
from datetime import datetime, timedelta

admin_bp = Blueprint('admin', __name__)

def is_admin():
    return current_user.is_authenticated and current_user.role == 'admin'

@admin_bp.route('/dashboard')
@login_required
def dashboard():
    if not is_admin():
        return redirect(url_for('auth.login'))
    
    # Pagination for Students
    page = request.args.get('page', 1, type=int)
    per_page = 20
    students_pagination = Student.query.order_by(desc(Student.created_at)).paginate(
        page=page, per_page=per_page, error_out=False
    )
    
    # Fetch Teachers
    teachers = User.query.filter_by(role='teacher').all()
    
    # System Statistics
    stats = {
        'total_students': Student.query.count(),
        'total_teachers': User.query.filter_by(role='teacher').count(),
        'total_attendance': Attendance.query.count(),
        'total_sessions': Session.query.count()
    }
    
    # Enrollment Chart Data (Last 7 days)
    today = datetime.utcnow().date()
    dates = [(today - timedelta(days=i)).strftime('%Y-%m-%d') for i in range(6, -1, -1)]
    enrollment_counts = []
    
    for date_str in dates:
        date_obj = datetime.strptime(date_str, '%Y-%m-%d')
        next_day = date_obj + timedelta(days=1)
        count = Student.query.filter(
            Student.created_at >= date_obj,
            Student.created_at < next_day
        ).count()
        enrollment_counts.append(count)
        
    chart_data = {
        'labels': dates,
        'data': enrollment_counts
    }
    
    return render_template('admin_dashboard.html', 
                         students=students_pagination.items,
                         pagination=students_pagination,
                         teachers=teachers, 
                         stats=stats,
                         chart_data=chart_data)

@admin_bp.route('/analytics')
@login_required
def analytics():
    if not is_admin(): return redirect(url_for('auth.login'))
    
    # Calculate Stats
    total_students = Student.query.count()
    total_sessions = Session.query.count()
    
    # Mock data for now (replace with complex queries in production)
    stats = {
        'avg_daily_attendance': 85,
        'active_students': total_students,
        'total_sessions': total_sessions
    }
    
    # Chart Data Preparation
    # 1. Trend (Last 30 Days)
    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=29)
    trend_labels = []
    trend_data = []
    
    current = start_date
    while current <= end_date:
        trend_labels.append(current.strftime('%d %b'))
        # Count attendance for this day
        count = Attendance.query.filter(
            func.date(Attendance.timestamp) == current
        ).filter_by(status='Present').count()
        trend_data.append(count)
        current += timedelta(days=1)
        
    # 2. Class Performance (Mock/Simple aggregation)
    # Group by class name and count students
    class_counts = db.session.query(
        Student.class_name, func.count(Student.id)
    ).group_by(Student.class_name).all()
    
    class_labels = [c[0] or 'Unknown' for c in class_counts]
    class_data = [c[1] for c in class_counts]
    
    # 3. Weekly Activity (Sessions per day of week)
    # This is harder to do database-agnostically without more complex SQL, so we'll mock it slightly based on recent sessions
    weekly_data = [0] * 6 # Mon-Sat
    recent_sessions = Session.query.filter(
        Session.created_at >= datetime.utcnow() - timedelta(days=7)
    ).all()
    
    for s in recent_sessions:
        day_idx = s.created_at.weekday()
        if day_idx < 6:
            weekly_data[day_idx] += 1
            
    charts = {
        'trend_labels': trend_labels,
        'trend_data': trend_data,
        'class_labels': class_labels,
        'class_data': class_data,
        'weekly_data': weekly_data
    }
    
    return render_template('analytics.html', stats=stats, charts=charts)

# ============================================================================
# STUDENT MANAGEMENT
# ============================================================================

@admin_bp.route('/register_student', methods=['GET', 'POST'])
@login_required
def register_student():
    if not is_admin():
        return redirect(url_for('auth.login'))
        
    if request.method == 'POST':
        data = request.get_json()
        if data:
            roll_number = data.get('roll_number')
            full_name = data.get('full_name')
            email = data.get('email')
            class_name = data.get('class_name', '')
            images = data.get('images')
            
            if Student.query.filter_by(roll_number=roll_number).first():
                return jsonify({'success': False, 'message': 'Roll number already exists'})
            
            # Process images (Face Recognition Pipeline)
            import numpy as np
            import cv2
            from utils.face_recognition import generate_embedding_batch

            decoded_images = []
            for img_data in images:
                try:
                    if ',' in img_data:
                        header, encoded = img_data.split(',', 1)
                    else:
                        encoded = img_data
                    img_bytes = base64.b64decode(encoded)
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if img is not None:
                        decoded_images.append(img)
                except Exception as e:
                    print(f"Error decoding image: {e}")
            
            if not decoded_images:
                return jsonify({'success': False, 'message': 'Failed to decode images'})
            
            result = generate_embedding_batch(decoded_images, enable_liveness=True)
            
            if not result['success']:
                return jsonify({'success': False, 'message': f"Face processing failed: {result.get('error')}"})
            
            # Create student record
            new_student = Student(
                roll_number=roll_number,
                full_name=full_name,
                email=email,
                class_name=class_name,
                photos_path="N/A",
                embedding=json.dumps(result['embedding']),  # Keep average for backward compatibility
                created_at=datetime.utcnow()
            )
            db.session.add(new_student)
            db.session.flush()  # Get student ID before commit
            
            # Store multiple embeddings if available
            from models import StudentEmbedding
            individual_embeddings = result.get('individual_embeddings', [])
            if individual_embeddings:
                for i, emb_data in enumerate(individual_embeddings):
                    emb_array = np.array(emb_data['embedding'], dtype=np.float32)
                    # L2 normalize for faster matching
                    norm = np.linalg.norm(emb_array)
                    if norm > 0:
                        emb_array = emb_array / norm
                    
                    student_emb = StudentEmbedding(
                        student_id=new_student.id,
                        embedding=emb_array.tobytes(),
                        quality_score=emb_data.get('quality_score', 1.0),
                        angle=emb_data.get('angle', 'front'),
                        is_normalized=True
                    )
                    db.session.add(student_emb)
            
            # Create User Account
            if not User.query.filter_by(username=roll_number).first():
                new_user = User(
                    username=roll_number,
                    password_hash=generate_password_hash(roll_number),
                    role='student'
                )
                db.session.add(new_user)
            
            db.session.commit()
            
            # Rebuild FAISS index with new student
            try:
                from utils.vector_store import get_vector_store
                store = get_vector_store()
                emb_array = np.array(result['embedding'], dtype=np.float32)
                store.add_student(new_student.id, emb_array, full_name, roll_number)
            except Exception:
                pass  # FAISS update is optional
            
            return jsonify({'success': True, 'message': 'Student registered successfully'})
            
    return render_template('register_student.html')

@admin_bp.route('/student/<int:id>', methods=['GET'])
@login_required
def get_student(id):
    if not is_admin(): return jsonify({'error': 'Unauthorized'}), 403
    student = Student.query.get_or_404(id)
    return jsonify({
        'id': student.id,
        'roll_number': student.roll_number,
        'full_name': student.full_name,
        'email': student.email,
        'class_name': student.class_name,
        'created_at': student.created_at.strftime('%Y-%m-%d %H:%M') if student.created_at else 'N/A'
    })

@admin_bp.route('/student/edit/<int:id>', methods=['POST'])
@login_required
def edit_student(id):
    if not is_admin(): return jsonify({'success': False, 'message': 'Unauthorized'})
    student = Student.query.get_or_404(id)
    
    data = request.get_json()
    student.full_name = data.get('full_name')
    student.email = data.get('email')
    student.class_name = data.get('class_name')
    
    try:
        db.session.commit()
        return jsonify({'success': True, 'message': 'Student updated successfully'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)})

@admin_bp.route('/student/delete/<int:id>', methods=['POST'])
@login_required
def delete_student(id):
    if not is_admin(): return jsonify({'success': False, 'message': 'Unauthorized'})
    student = Student.query.get_or_404(id)
    
    try:
        # Delete associated User account
        user = User.query.filter_by(username=student.roll_number).first()
        if user:
            db.session.delete(user)
            
        # Attendance records are deleted via cascade if configured, otherwise manual:
        Attendance.query.filter_by(student_id=student.id).delete()
        
        db.session.delete(student)
        db.session.commit()
        return jsonify({'success': True, 'message': 'Student deleted successfully'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)})

@admin_bp.route('/export_students')
@login_required
def export_students():
    if not is_admin(): return redirect(url_for('auth.login'))
    
    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerow(['Roll Number', 'Full Name', 'Email', 'Class', 'Enrollment Date'])
    
    students = Student.query.all()
    for s in students:
        cw.writerow([
            s.roll_number, 
            s.full_name, 
            s.email, 
            s.class_name or '', 
            s.created_at.strftime('%Y-%m-%d') if s.created_at else ''
        ])
        
    output = io.BytesIO()
    output.write(si.getvalue().encode('utf-8'))
    output.seek(0)
    
    return send_file(output, mimetype='text/csv', download_name='students_export.csv', as_attachment=True)

# ============================================================================
# TEACHER MANAGEMENT
# ============================================================================

@admin_bp.route('/teacher/add', methods=['POST'])
@login_required
def add_teacher():
    if not is_admin(): return jsonify({'success': False, 'message': 'Unauthorized'})
    
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    
    if User.query.filter_by(username=username).first():
        return jsonify({'success': False, 'message': 'Username already exists'})
        
    new_teacher = User(
        username=username,
        password_hash=generate_password_hash(password),
        role='teacher'
    )
    db.session.add(new_teacher)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Teacher added successfully'})

@admin_bp.route('/teacher/delete/<int:id>', methods=['POST'])
@login_required
def delete_teacher(id):
    if not is_admin(): return jsonify({'success': False, 'message': 'Unauthorized'})
    user = User.query.get_or_404(id)
    
    if user.role != 'teacher':
        return jsonify({'success': False, 'message': 'Can only delete teacher accounts'})
    
    try:
        # First, delete all timetable entries assigned to this teacher
        TimetableEntry.query.filter_by(teacher_id=id).delete()
        
        # Also delete any sessions where this teacher was the substitute
        Session.query.filter_by(substitute_teacher_id=id).update({'substitute_teacher_id': None})
        
        # Now delete the teacher
        db.session.delete(user)
        db.session.commit()
        return jsonify({'success': True, 'message': 'Teacher and their timetable entries deleted successfully'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)})

@admin_bp.route('/teacher/reset_password/<int:id>', methods=['POST'])
@login_required
def reset_teacher_password(id):
    if not is_admin(): return jsonify({'success': False, 'message': 'Unauthorized'})
    user = User.query.get_or_404(id)
    
    data = request.get_json()
    new_password = data.get('new_password')
    
    user.password_hash = generate_password_hash(new_password)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Password reset successfully'})

# ============================================================================
# DATABASE MANAGEMENT
# ============================================================================

@admin_bp.route('/db/backup')
@login_required
def backup_db():
    if not is_admin(): return redirect(url_for('auth.login'))
    
    db_path = os.path.join('instance', 'attenface.db')
    if os.path.exists(db_path):
        return send_file(db_path, download_name=f'backup_{datetime.now().strftime("%Y%m%d")}.db', as_attachment=True)
    return "Database file not found", 404

@admin_bp.route('/db/cleanup', methods=['POST'])
@login_required
def cleanup_db():
    if not is_admin(): return jsonify({'success': False, 'message': 'Unauthorized'})
    
    days = request.get_json().get('days', 30)
    cutoff_date = datetime.utcnow() - timedelta(days=int(days))
    
    try:
        deleted = Attendance.query.filter(Attendance.timestamp < cutoff_date).delete()
        db.session.commit()
        return jsonify({'success': True, 'message': f'Deleted {deleted} old attendance records'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)})


# ============================================================================
# AUDIT LOG VIEWER
# ============================================================================

@admin_bp.route('/audit_logs')
@login_required
def audit_logs():
    if not is_admin():
        return redirect(url_for('auth.login'))
    
    # Pagination
    page = request.args.get('page', 1, type=int)
    per_page = 50
    
    # Filter options
    action_filter = request.args.get('action', '')
    
    query = AuditLog.query.order_by(desc(AuditLog.timestamp))
    
    if action_filter:
        query = query.filter(AuditLog.action == action_filter)
    
    logs_pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    
    # Get unique actions for filter dropdown
    actions = db.session.query(AuditLog.action).distinct().all()
    action_list = [a[0] for a in actions]
    
    return render_template('audit_logs.html', 
                          logs=logs_pagination.items,
                          pagination=logs_pagination,
                          actions=action_list,
                          current_action=action_filter)


@admin_bp.route('/audit_logs/api')
@login_required
def audit_logs_api():
    """API endpoint for audit logs (for AJAX loading)"""
    if not is_admin():
        return jsonify({'error': 'Unauthorized'}), 403
    
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 50, type=int)
    
    logs_pagination = AuditLog.query.order_by(desc(AuditLog.timestamp)).paginate(
        page=page, per_page=per_page, error_out=False
    )
    
    return jsonify({
        'logs': [{
            'id': log.id,
            'username': log.username,
            'action': log.action,
            'details': log.details,
            'ip_address': log.ip_address,
            'timestamp': log.timestamp.strftime('%Y-%m-%d %H:%M:%S')
        } for log in logs_pagination.items],
        'total': logs_pagination.total,
        'pages': logs_pagination.pages,
        'current_page': page
    })


# ============================================================================
# FACE RE-ENROLLMENT
# ============================================================================

@admin_bp.route('/student/reenroll/<int:id>', methods=['GET'])
@login_required
def reenroll_student_page(id):
    """Page for re-enrolling a student's face"""
    if not is_admin():
        return redirect(url_for('auth.login'))
    
    student = Student.query.get_or_404(id)
    return render_template('reenroll_student.html', student=student)


@admin_bp.route('/student/reenroll/<int:id>', methods=['POST'])
@login_required
def reenroll_student(id):
    """Process face re-enrollment"""
    if not is_admin():
        return jsonify({'success': False, 'message': 'Unauthorized'})
    
    student = Student.query.get_or_404(id)
    data = request.get_json()
    images = data.get('images', [])
    
    if not images:
        return jsonify({'success': False, 'message': 'No images provided'})
    
    try:
        import numpy as np
        import cv2
        from utils.face_recognition import generate_embedding_batch
        
        decoded_images = []
        for img_data in images:
            try:
                if ',' in img_data:
                    header, encoded = img_data.split(',', 1)
                else:
                    encoded = img_data
                img_bytes = base64.b64decode(encoded)
                nparr = np.frombuffer(img_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is not None:
                    decoded_images.append(img)
            except Exception as e:
                print(f"Error decoding image: {e}")
        
        if not decoded_images:
            return jsonify({'success': False, 'message': 'Failed to decode images'})
        
        result = generate_embedding_batch(decoded_images, enable_liveness=True)
        
        if not result['success']:
            return jsonify({'success': False, 'message': f"Face processing failed: {result.get('error')}"})
        
        # Update student embedding
        student.embedding = json.dumps(result['embedding'])
        
        # Audit log
        AuditLog.log(
            action='FACE_REENROLL',
            user=current_user,
            details=f'Face re-enrolled for student: {student.full_name} ({student.roll_number})',
            ip_address=request.remote_addr
        )
        db.session.commit()
        
        return jsonify({'success': True, 'message': f'Face re-enrolled for {student.full_name}'})
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)})


# ============================================================================
# SUBJECT MANAGEMENT
# ============================================================================

@admin_bp.route('/subjects')
@login_required
def subjects_page():
    """View and manage subjects"""
    if not is_admin():
        return redirect(url_for('auth.login'))
    
    subjects = Subject.query.order_by(Subject.short_name).all()
    return render_template('admin_subjects.html', subjects=subjects)


@admin_bp.route('/subjects/add', methods=['POST'])
@login_required
def add_subject():
    """Add a new subject"""
    if not is_admin():
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    data = request.get_json()
    code = data.get('code', '').strip()
    short_name = data.get('short_name', '').strip().upper()
    full_name = data.get('full_name', '').strip()
    is_lab = data.get('is_lab', False)
    
    if not all([code, short_name, full_name]):
        return jsonify({'success': False, 'message': 'All fields are required'}), 400
    
    # Check for duplicates
    if Subject.query.filter_by(code=code).first():
        return jsonify({'success': False, 'message': 'Subject code already exists'}), 400
    
    try:
        subject = Subject(
            code=code,
            short_name=short_name,
            full_name=full_name,
            is_lab=is_lab
        )
        db.session.add(subject)
        db.session.commit()
        
        return jsonify({
            'success': True, 
            'message': f'Subject {short_name} added successfully',
            'subject': {
                'id': subject.id,
                'code': subject.code,
                'short_name': subject.short_name,
                'full_name': subject.full_name,
                'is_lab': subject.is_lab
            }
        })
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


@admin_bp.route('/subjects/delete/<int:id>', methods=['POST'])
@login_required
def delete_subject(id):
    """Delete a subject"""
    if not is_admin():
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    subject = Subject.query.get_or_404(id)
    
    # Check if subject is used in timetable
    if subject.timetable_entries:
        return jsonify({
            'success': False, 
            'message': 'Cannot delete: Subject is used in timetable. Remove from timetable first.'
        }), 400
    
    try:
        db.session.delete(subject)
        db.session.commit()
        return jsonify({'success': True, 'message': 'Subject deleted'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


# ============================================================================
# TIMETABLE MANAGEMENT
# ============================================================================

@admin_bp.route('/timetable')
@login_required
def timetable_page():
    """View and manage timetable"""
    if not is_admin():
        return redirect(url_for('auth.login'))
    
    subjects = Subject.query.order_by(Subject.short_name).all()
    teachers = User.query.filter_by(role='teacher').all()
    time_slots = TimeSlot.query.order_by(TimeSlot.slot_number).all()
    
    # Get all timetable entries organized by day and slot
    timetable = {}
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
    
    for day_idx, day_name in enumerate(days):
        timetable[day_idx] = {'name': day_name, 'slots': {}}
        for slot in time_slots:
            entry = TimetableEntry.query.filter_by(
                day_of_week=day_idx,
                time_slot_id=slot.id
            ).first()
            timetable[day_idx]['slots'][slot.id] = entry
    
    return render_template('admin_timetable.html', 
                          subjects=subjects,
                          teachers=teachers,
                          time_slots=time_slots,
                          timetable=timetable,
                          days=days)


@admin_bp.route('/timetable/entry', methods=['POST'])
@login_required
def add_timetable_entry():
    """Add or update a timetable entry. Labs auto-allocate 2 consecutive slots."""
    if not is_admin():
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    data = request.get_json()
    day_of_week = data.get('day_of_week')
    time_slot_id = data.get('time_slot_id')
    subject_id = data.get('subject_id')
    teacher_id = data.get('teacher_id')
    room_number = data.get('room_number', '').strip()
    section_name = data.get('section_name', '').strip()
    
    if not all([day_of_week is not None, time_slot_id, subject_id, teacher_id]):
        return jsonify({'success': False, 'message': 'All fields are required'}), 400
    
    try:
        # Get subject to check if it's a lab
        subject = Subject.query.get(subject_id)
        if not subject:
            return jsonify({'success': False, 'message': 'Subject not found'}), 404
        
        # Determine how many slots to allocate (Lab = 2 hours = 2 slots, Theory = 1 slot)
        num_slots = 2 if subject.is_lab else 1
        
        # Get all time slots to find consecutive ones
        all_slots = TimeSlot.query.filter_by(is_break=False).order_by(TimeSlot.slot_number).all()
        slot_ids = [s.id for s in all_slots]
        
        # Find the starting slot index
        try:
            start_idx = slot_ids.index(time_slot_id)
        except ValueError:
            return jsonify({'success': False, 'message': 'Invalid time slot'}), 400
        
        # Check if we can allocate the required number of slots
        if subject.is_lab and start_idx + num_slots > len(slot_ids):
            return jsonify({
                'success': False, 
                'message': 'Lab requires 2 consecutive slots. Not enough slots available.'
            }), 400
        
        slots_to_fill = slot_ids[start_idx:start_idx + num_slots]
        message = f"Added {subject.short_name}"
        
        for slot_id in slots_to_fill:
            # Check if entry exists for this day/slot
            existing = TimetableEntry.query.filter_by(
                day_of_week=day_of_week,
                time_slot_id=slot_id
            ).first()
            
            if existing:
                # Update existing entry
                existing.subject_id = subject_id
                existing.teacher_id = teacher_id
                existing.room_number = room_number
                existing.section_name = section_name
                existing.is_active = True
            else:
                # Create new entry
                entry = TimetableEntry(
                    day_of_week=day_of_week,
                    time_slot_id=slot_id,
                    subject_id=subject_id,
                    teacher_id=teacher_id,
                    room_number=room_number,
                    section_name=section_name
                )
                db.session.add(entry)
        
        if subject.is_lab:
            message = f"Added {subject.short_name} (Lab - 2 hours)"
        
        db.session.commit()
        return jsonify({'success': True, 'message': message})
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


@admin_bp.route('/timetable/entry/<int:day>/<int:slot_id>', methods=['DELETE'])
@login_required
def delete_timetable_entry(day, slot_id):
    """Remove a timetable entry"""
    if not is_admin():
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    entry = TimetableEntry.query.filter_by(
        day_of_week=day,
        time_slot_id=slot_id
    ).first()
    
    if not entry:
        return jsonify({'success': False, 'message': 'Entry not found'}), 404
    
    try:
        db.session.delete(entry)
        db.session.commit()
        return jsonify({'success': True, 'message': 'Entry removed'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


@admin_bp.route('/timetable/api')
@login_required
def timetable_api():
    """Get timetable data as JSON"""
    if not is_admin():
        return jsonify({'error': 'Unauthorized'}), 403
    
    entries = TimetableEntry.query.filter_by(is_active=True).all()
    
    return jsonify({
        'entries': [{
            'id': e.id,
            'day_of_week': e.day_of_week,
            'time_slot_id': e.time_slot_id,
            'subject_id': e.subject_id,
            'subject_name': e.subject.short_name,
            'teacher_id': e.teacher_id,
            'teacher_name': e.teacher.username,
            'room_number': e.room_number,
            'section_name': e.section_name
        } for e in entries]
    })

