from flask import Blueprint, render_template, redirect, url_for, request, jsonify, send_file
from flask_login import login_required, current_user
from models import Student, Attendance, Session, User, TimetableEntry, TimeSlot, Subject
from extensions import db
from sqlalchemy import func, desc
from datetime import datetime, timedelta
from werkzeug.security import check_password_hash, generate_password_hash
import csv
import io

student_bp = Blueprint('student', __name__)

@student_bp.route('/dashboard')
@login_required
def dashboard():
    if current_user.role != 'student':
        return redirect(url_for('auth.login'))
        
    student = Student.query.filter_by(roll_number=current_user.username).first()
    if not student:
        return render_template('student_dashboard.html', error="Student profile not found")
        
    # --- Statistics Calculation ---
    
    # 1. Total Sessions & Attendance
    # Get all sessions for the student's class (if class_name is set) or all sessions
    # For simplicity, we'll count attendance records as the primary source of truth for "sessions attended"
    # But to get "Total Sessions Held", we need to query Session table.
    
    # Assuming student belongs to a class, we count sessions for that class
    total_sessions_query = Session.query.filter_by(status='completed')
    if student.class_name:
        total_sessions_query = total_sessions_query.filter_by(class_name=student.class_name)
    total_sessions = total_sessions_query.count()
    
    # Attendance Counts
    attendance_records = Attendance.query.filter_by(student_id=student.id).order_by(Attendance.timestamp.desc()).all()
    present_count = sum(1 for r in attendance_records if r.status == 'Present')
    absent_count = sum(1 for r in attendance_records if r.status == 'Absent')
    
    # Overall Percentage
    overall_percentage = 0
    if total_sessions > 0:
        overall_percentage = (present_count / total_sessions) * 100
    elif attendance_records: # Fallback if session count logic is tricky
        overall_percentage = (present_count / len(attendance_records)) * 100
        
    # 2. Monthly Stats
    today = datetime.utcnow()
    first_day_month = today.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    month_records = [r for r in attendance_records if r.timestamp >= first_day_month]
    month_present = sum(1 for r in month_records if r.status == 'Present')
    month_total = len(month_records)
    month_percentage = (month_present / month_total * 100) if month_total > 0 else 0
    
    # 3. Last 7 Days Trend
    dates = [(today - timedelta(days=i)).date() for i in range(6, -1, -1)]
    trend_data = []
    for d in dates:
        # Count present records for this day
        count = sum(1 for r in attendance_records if r.timestamp.date() == d and r.status == 'Present')
        trend_data.append(count)
        
    # 4. Subject-wise Attendance
    # Group by session.subject
    subject_stats = {}
    for r in attendance_records:
        subj = r.session.subject
        if subj not in subject_stats:
            subject_stats[subj] = {'present': 0, 'total': 0}
        subject_stats[subj]['total'] += 1
        if r.status == 'Present':
            subject_stats[subj]['present'] += 1
            
    subject_labels = list(subject_stats.keys())
    subject_data = [ (stats['present'] / stats['total'] * 100) for stats in subject_stats.values() ]

    stats = {
        'total_sessions': total_sessions,
        'present': present_count,
        'absent': absent_count,
        'overall_percentage': round(overall_percentage, 1),
        'month_percentage': round(month_percentage, 1),
        'trend_labels': [d.strftime('%a') for d in dates],
        'trend_data': trend_data,
        'subject_labels': subject_labels,
        'subject_data': subject_data
    }

    # =========================================================================
    # TIMETABLE - Today's and Tomorrow's Schedule
    # =========================================================================
    now = datetime.now()
    current_day = now.weekday()  # 0=Mon, 6=Sun
    tomorrow_day = (current_day + 1) % 7  # Next day, wraps around
    
    def get_schedule_for_day(day_of_week):
        """Get merged timetable entries for a specific day"""
        entries = TimetableEntry.query.filter_by(
            day_of_week=day_of_week,
            is_active=True
        ).join(TimeSlot).order_by(TimeSlot.slot_number).all()
        
        # Merge consecutive lab slots
        schedule = []
        skip_next = False
        
        for i, entry in enumerate(entries):
            if skip_next:
                skip_next = False
                continue
            
            end_time = entry.time_slot.end_time
            is_merged = False
            
            # Check if next entry is same subject (consecutive lab slots)
            if i + 1 < len(entries):
                next_entry = entries[i + 1]
                if (next_entry.subject_id == entry.subject_id and 
                    next_entry.time_slot.slot_number == entry.time_slot.slot_number + 1):
                    end_time = next_entry.time_slot.end_time
                    is_merged = True
                    skip_next = True
            
            schedule.append({
                'entry': entry,
                'merged_end_time': end_time,
                'is_lab': entry.subject.is_lab if entry.subject else False
            })
        
        return schedule
    
    today_schedule = get_schedule_for_day(current_day)
    tomorrow_schedule = get_schedule_for_day(tomorrow_day)
    
    # Day names for display
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    today_name = day_names[current_day]
    tomorrow_name = day_names[tomorrow_day]

    return render_template('student_dashboard.html', 
                         student=student, 
                         attendance_records=attendance_records,
                         stats=stats,
                         today_schedule=today_schedule,
                         tomorrow_schedule=tomorrow_schedule,
                         today_name=today_name,
                         tomorrow_name=tomorrow_name)

@student_bp.route('/api/calendar_events')
@login_required
def calendar_events():
    if current_user.role != 'student': return jsonify([])
    
    student = Student.query.filter_by(roll_number=current_user.username).first()
    if not student: return jsonify([])
    
    records = Attendance.query.filter_by(student_id=student.id).all()
    events = []
    
    for r in records:
        color = '#198754' if r.status == 'Present' else '#dc3545' # Success green / Danger red
        events.append({
            'title': f"{r.session.subject} ({r.status})",
            'start': r.timestamp.strftime('%Y-%m-%d'),
            'color': color,
            'url': '#' # Could link to session details
        })
        
    return jsonify(events)

@student_bp.route('/profile/update', methods=['POST'])
@login_required
def update_profile():
    if current_user.role != 'student': return jsonify({'success': False, 'message': 'Unauthorized'})
    
    student = Student.query.filter_by(roll_number=current_user.username).first()
    data = request.get_json()
    new_email = data.get('email')
    
    # Check uniqueness
    existing = Student.query.filter_by(email=new_email).first()
    if existing and existing.id != student.id:
        return jsonify({'success': False, 'message': 'Email already in use'})
        
    student.email = new_email
    try:
        db.session.commit()
        return jsonify({'success': True, 'message': 'Profile updated'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)})

@student_bp.route('/profile/change_password', methods=['POST'])
@login_required
def change_password():
    if current_user.role != 'student': return jsonify({'success': False, 'message': 'Unauthorized'})
    
    data = request.get_json()
    current_pw = data.get('current_password')
    new_pw = data.get('new_password')
    
    if not check_password_hash(current_user.password_hash, current_pw):
        return jsonify({'success': False, 'message': 'Incorrect current password'})
        
    current_user.password_hash = generate_password_hash(new_pw)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Password changed successfully'})

@student_bp.route('/export/csv')
@login_required
def export_csv():
    if current_user.role != 'student': return redirect(url_for('auth.login'))
    
    student = Student.query.filter_by(roll_number=current_user.username).first()
    records = Attendance.query.filter_by(student_id=student.id).order_by(Attendance.timestamp.desc()).all()
    
    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerow(['Date', 'Time', 'Subject', 'Status', 'Marked By'])
    
    for r in records:
        cw.writerow([
            r.timestamp.strftime('%Y-%m-%d'),
            r.timestamp.strftime('%H:%M'),
            r.session.subject,
            r.status,
            'Face ID' if r.marked_by_face_recognition else 'Manual'
        ])
        
    output = io.BytesIO()
    output.write(si.getvalue().encode('utf-8'))
    output.seek(0)
    
    return send_file(output, mimetype='text/csv', download_name='my_attendance.csv', as_attachment=True)
