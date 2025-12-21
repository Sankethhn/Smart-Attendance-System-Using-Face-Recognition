from flask import Blueprint, render_template, request, redirect, url_for, send_file, flash, jsonify
from flask_login import login_required, current_user
from extensions import db
from models import Student, Attendance, Session, Class, TimetableEntry, TimeSlot, Subject
from datetime import datetime
import pandas as pd
import io

teacher_bp = Blueprint('teacher', __name__)

@teacher_bp.route('/dashboard')
@login_required
def dashboard():
    if current_user.role != 'teacher':
        return redirect(url_for('auth.login'))
    
    # Get teacher's active session (if any)
    active_session = Session.query.filter_by(
        teacher_id=current_user.id,
        status='active'
    ).first()
    
    # Also check for paused sessions
    paused_session = Session.query.filter_by(
        teacher_id=current_user.id,
        status='paused'
    ).first()
    
    current_session = active_session or paused_session
    
    # Get recent sessions (last 10)
    recent_sessions = Session.query.filter_by(
        teacher_id=current_user.id
    ).order_by(Session.start_time.desc()).limit(10).all()
    
    # Calculate Dashboard Stats
    total_classes = Class.query.filter_by(teacher_id=current_user.id).count()
    
    today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    todays_sessions = Session.query.filter(
        Session.teacher_id == current_user.id,
        Session.start_time >= today_start
    ).count()
    
    # Calculate average attendance across all completed sessions
    all_sessions = Session.query.filter_by(teacher_id=current_user.id, status='completed').all()
    total_attendance_rate = 0
    if all_sessions:
        rates = []
        for s in all_sessions:
            total = s.total_present + s.total_absent
            if total > 0:
                rates.append((s.total_present / total) * 100)
        
        if rates:
            total_attendance_rate = sum(rates) / len(rates)
            
    stats = {
        'total_classes': total_classes,
        'avg_attendance': round(total_attendance_rate, 1)
    }
    
    
    # =========================================================================
    # TIMETABLE INTEGRATION - Current Period Detection
    # =========================================================================
    now = datetime.now()
    current_time = now.time()
    current_day = now.weekday()  # 0=Mon, 6=Sun
    
    # Get current timetable entry (if any class is scheduled now)
    current_entry = None
    current_slot = None
    next_entry = None
    today_schedule = []
    
    # Find current time slot
    current_slot = TimeSlot.query.filter(
        TimeSlot.start_time <= current_time,
        TimeSlot.end_time > current_time
    ).first()
    
    if current_slot and not current_slot.is_break:
        # Find timetable entry for current slot
        current_entry = TimetableEntry.query.filter_by(
            day_of_week=current_day,
            time_slot_id=current_slot.id,
            is_active=True
        ).first()
    
    # Get today's full schedule (ONLY for current teacher)
    today_entries = TimetableEntry.query.filter_by(
        day_of_week=current_day,
        teacher_id=current_user.id,  # Filter by current teacher!
        is_active=True
    ).join(TimeSlot).order_by(TimeSlot.slot_number).all()
    
    # Merge consecutive slots for the same subject (labs)
    merged_schedule = []
    skip_next = False
    
    for i, entry in enumerate(today_entries):
        if skip_next:
            skip_next = False
            continue
        
        # Check if next entry is same subject (consecutive lab slots)
        is_merged = False
        end_time = entry.time_slot.end_time
        
        if i + 1 < len(today_entries):
            next_entry = today_entries[i + 1]
            if (next_entry.subject_id == entry.subject_id and 
                next_entry.time_slot.slot_number == entry.time_slot.slot_number + 1):
                # Merge: use next entry's end time
                end_time = next_entry.time_slot.end_time
                is_merged = True
                skip_next = True
        
        merged_schedule.append({
            'entry': entry,
            'is_current': current_entry and entry.id == current_entry.id,
            'is_past': entry.time_slot.end_time <= current_time,
            'is_yours': True,  # All entries are yours since we filter by teacher_id
            'merged_end_time': end_time,  # For display
            'is_merged': is_merged  # True if this is a 2-hour lab
        })
    
    today_schedule = merged_schedule
    
    # Find next class for this teacher
    if not current_entry or current_entry.teacher_id != current_user.id:
        next_entries = TimetableEntry.query.filter_by(
            day_of_week=current_day,
            teacher_id=current_user.id,
            is_active=True
        ).join(TimeSlot).filter(
            TimeSlot.start_time > current_time
        ).order_by(TimeSlot.slot_number).first()
        next_entry = next_entries
    
    # =========================================================================
    # TOMORROW'S SCHEDULE - For preparation
    # =========================================================================
    tomorrow_day = (current_day + 1) % 7  # Next day, wraps around
    
    tomorrow_entries = TimetableEntry.query.filter_by(
        day_of_week=tomorrow_day,
        teacher_id=current_user.id,
        is_active=True
    ).join(TimeSlot).order_by(TimeSlot.slot_number).all()
    
    # Merge consecutive lab slots for tomorrow
    tomorrow_schedule = []
    skip_next = False
    
    for i, entry in enumerate(tomorrow_entries):
        if skip_next:
            skip_next = False
            continue
        
        end_time = entry.time_slot.end_time
        is_merged = False
        
        if i + 1 < len(tomorrow_entries):
            next_entry_tom = tomorrow_entries[i + 1]
            if (next_entry_tom.subject_id == entry.subject_id and 
                next_entry_tom.time_slot.slot_number == entry.time_slot.slot_number + 1):
                end_time = next_entry_tom.time_slot.end_time
                is_merged = True
                skip_next = True
        
        tomorrow_schedule.append({
            'entry': entry,
            'merged_end_time': end_time,
            'is_lab': entry.subject.is_lab if entry.subject else False
        })
    
    # Day names for display
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    today_name = day_names[current_day]
    tomorrow_name = day_names[tomorrow_day]
    
    # Get all teachers for substitute dropdown
    from models import User
    all_teachers = User.query.filter_by(role='teacher').all()
    
    # Get ALL subjects assigned to this teacher (from timetable entries)
    # This ensures the dropdown has subjects even on days with no classes
    teacher_entries = TimetableEntry.query.filter_by(
        teacher_id=current_user.id,
        is_active=True
    ).all()
    
    # Get unique subjects
    teacher_subjects = list({e.subject for e in teacher_entries if e.subject})
    
    return render_template('teacher_dashboard.html', 
                         active_session=current_session,
                         recent_sessions=recent_sessions,
                         stats=stats,
                         # Timetable data
                         current_entry=current_entry,
                         current_slot=current_slot,
                         next_entry=next_entry,
                         today_schedule=today_schedule,
                         tomorrow_schedule=tomorrow_schedule,
                         today_name=today_name,
                         tomorrow_name=tomorrow_name,
                         all_teachers=all_teachers,
                         teacher_subjects=teacher_subjects)

# ============================================================================
# SESSION MANAGEMENT ROUTES  
# ============================================================================
# Note: Legacy class management routes removed. Use timetable for class scheduling.
# Session start options:
#   - start_from_timetable: One-click start from scheduled slot
#   - start_custom_session: Extra class or substitute session

@teacher_bp.route('/start_from_timetable', methods=['POST'])
@login_required
def start_from_timetable():
    """
    Start a session directly from a timetable entry.
    Auto-fills class name, subject, room from timetable data.
    """
    if current_user.role != 'teacher':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    # Check if teacher already has an active or paused session
    existing = Session.query.filter(
        Session.teacher_id == current_user.id,
        Session.status.in_(['active', 'paused'])
    ).first()
    
    if existing:
        return jsonify({
            'success': False,
            'message': 'You already have an active session. Please end it first.'
        }), 400
    
    data = request.get_json()
    timetable_entry_id = data.get('timetable_entry_id')
    
    if not timetable_entry_id:
        return jsonify({'success': False, 'message': 'Timetable entry ID required'}), 400
    
    # Get the timetable entry
    entry = TimetableEntry.query.get(timetable_entry_id)
    if not entry:
        return jsonify({'success': False, 'message': 'Timetable entry not found'}), 404
    
    try:
        # Build class name from timetable data
        class_name = entry.section_name or f"Room {entry.room_number or 'N/A'}"
        
        new_session = Session(
            teacher_id=current_user.id,
            class_id=None,  # Timetable-based sessions don't use legacy Class model
            class_name=class_name,
            subject=entry.subject.full_name,
            start_time=datetime.utcnow(),
            status='active',
            notes=f"Started from timetable - {entry.subject.short_name}",
            timetable_entry_id=timetable_entry_id,
            substitute_teacher_id=None if entry.teacher_id == current_user.id else current_user.id
        )
        
        db.session.add(new_session)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Session started for {entry.subject.full_name}',
            'session_id': new_session.id
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


@teacher_bp.route('/start_custom_session', methods=['POST'])
@login_required
def start_custom_session():
    """
    Start a custom session (Extra Class or Substitute).
    Used when teacher wants to take an unscheduled class.
    """
    if current_user.role != 'teacher':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    # Check for existing active session
    existing = Session.query.filter(
        Session.teacher_id == current_user.id,
        Session.status.in_(['active', 'paused'])
    ).first()
    
    if existing:
        return jsonify({
            'success': False,
            'message': 'You already have an active session. Please end it first.'
        }), 400
    
    data = request.get_json()
    subject_id = data.get('subject_id')
    subject_name = data.get('subject_name', '').strip()
    notes = data.get('notes', '').strip()
    is_substitute = data.get('is_substitute', False)
    substitute_for = data.get('substitute_for')  # Teacher ID being covered
    
    if not subject_name:
        # Try to get from subject_id
        if subject_id:
            subject = Subject.query.get(subject_id)
            if subject:
                subject_name = subject.full_name
    
    if not subject_name:
        return jsonify({'success': False, 'message': 'Subject name is required'}), 400
    
    try:
        session_notes = f"Custom session - {subject_name}"
        if is_substitute and substitute_for:
            from models import User
            original_teacher = User.query.get(substitute_for)
            if original_teacher:
                session_notes = f"Substitute for {original_teacher.username} - {subject_name}"
        
        # For single-section system, use subject name as class identifier
        new_session = Session(
            teacher_id=current_user.id,
            class_id=None,
            class_name=subject_name,  # Use subject name as class identifier
            subject=subject_name,
            start_time=datetime.utcnow(),
            status='active',
            notes=notes or session_notes,
            timetable_entry_id=None,
            substitute_teacher_id=substitute_for if is_substitute else None
        )
        
        db.session.add(new_session)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Session started for {subject_name}',
            'session_id': new_session.id
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


@teacher_bp.route('/session/<int:session_id>/control', methods=['POST'])
@login_required
def session_control(session_id):
    """Pause, Resume, or End session"""
    if current_user.role != 'teacher': return jsonify({'success': False}), 403
    
    session = Session.query.get_or_404(session_id)
    if session.teacher_id != current_user.id: return jsonify({'success': False}), 403
    
    data = request.get_json()
    action = data.get('action')
    
    try:
        if action == 'pause':
            session.status = 'paused'
            session.paused_at = datetime.utcnow()
        elif action == 'resume':
            session.status = 'active'
            session.paused_at = None # Reset pause time or handle duration logic if needed
        elif action == 'end':
            session.status = 'completed'
            session.end_time = datetime.utcnow()
        elif action == 'cancel':
            session.status = 'cancelled'
            session.end_time = datetime.utcnow()
            
        db.session.commit()
        return jsonify({'success': True, 'status': session.status})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500

@teacher_bp.route('/end_session/<int:session_id>', methods=['POST'])
@login_required
def end_session(session_id):
    # Legacy wrapper for backward compatibility if needed, or redirect to control
    return session_control(session_id)

@teacher_bp.route('/cancel_session/<int:session_id>', methods=['POST'])
@login_required
def cancel_session(session_id):
    # Legacy wrapper
    return session_control(session_id)

# ============================================================================
# ATTENDANCE MARKING ROUTES
# ============================================================================

@teacher_bp.route('/edit_attendance/<int:session_id>', methods=['GET'])
@login_required
def edit_attendance(session_id):
    if current_user.role != 'teacher': return redirect(url_for('auth.login'))
    
    session = Session.query.get_or_404(session_id)
    if session.teacher_id != current_user.id:
        flash('Unauthorized access', 'danger')
        return redirect(url_for('teacher.dashboard'))
        
    # Get students for this session's class, or all students if legacy
    if session.class_id:
        students = session.course_class.students
    else:
        students = Student.query.all()
        
    # Create a dictionary of current attendance status
    attendance_dict = {r.student_id: r.status for r in session.attendance_records}
    
    return render_template('edit_attendance.html', 
                         session=session, 
                         students=students, 
                         attendance_dict=attendance_dict)

@teacher_bp.route('/update_attendance/<int:session_id>', methods=['POST'])
@login_required
def update_attendance(session_id):
    if current_user.role != 'teacher': return redirect(url_for('auth.login'))
    
    session = Session.query.get_or_404(session_id)
    if session.teacher_id != current_user.id:
        flash('Unauthorized access', 'danger')
        return redirect(url_for('teacher.dashboard'))
        
    # Get list of student IDs marked as present
    present_ids = request.form.getlist('present_students')
    present_ids = [int(pid) for pid in present_ids]
    
    try:
        # Get relevant students
        if session.class_id:
            students = session.course_class.students
        else:
            students = Student.query.all()
            
        for student in students:
            status = 'Present' if student.id in present_ids else 'Absent'
            
            # Check if record exists
            record = Attendance.query.filter_by(
                session_id=session.id,
                student_id=student.id
            ).first()
            
            if record:
                record.status = status
                record.timestamp = datetime.utcnow()
            else:
                new_record = Attendance(
                    session_id=session.id,
                    student_id=student.id,
                    status=status,
                    timestamp=datetime.utcnow()
                )
                db.session.add(new_record)
                
        db.session.commit()
        flash('Attendance updated successfully', 'success')
        
    except Exception as e:
        db.session.rollback()
        flash(f'Error updating attendance: {str(e)}', 'danger')
        
    return redirect(url_for('teacher.dashboard'))

@teacher_bp.route('/take_attendance', methods=['GET'])
@login_required
def take_attendance():
    if current_user.role != 'teacher': return redirect(url_for('auth.login'))
    
    active_session = Session.query.filter(
        Session.teacher_id == current_user.id,
        Session.status.in_(['active', 'paused'])
    ).first()
    
    if not active_session:
        flash('Please start a session first', 'warning')
        return redirect(url_for('teacher.dashboard'))
        
    # Get students for this session
    # For timetable-based sessions: Show ALL students (timetable manages scheduling, not student lists)
    # For legacy class-based sessions: Use the class's student list
    
    students = []
    if active_session.class_id:
        # Legacy class-based session
        course_class = Class.query.get(active_session.class_id)
        if course_class:
            students = course_class.students
    else:
        # Timetable-based or custom session: Show ALL students
        # Since timetable manages scheduling (not student enrollment),
        # teachers see all students and mark attendance accordingly
        students = Student.query.order_by(Student.roll_number).all()

    # Get current attendance status
    attendance_map = {r.student_id: r.status for r in active_session.attendance_records}
    
    return render_template('take_attendance.html', 
                         session=active_session, 
                         students=students,
                         attendance_map=attendance_map)

@teacher_bp.route('/scan_face', methods=['POST'])
@login_required
def scan_face():
    """Scan face and mark attendance"""
    if current_user.role != 'teacher': return jsonify({'success': False}), 403
    
    active_session = Session.query.filter(
        Session.teacher_id == current_user.id,
        Session.status == 'active' # Only scan in active sessions
    ).first()
    
    if not active_session:
        return jsonify({'success': False, 'message': 'No active session'}), 400

    data = request.get_json()
    image_data = data.get('image')
    
    if not image_data: return jsonify({'success': False}), 400
        
    import base64
    import numpy as np
    import cv2
    from utils.face_recognition import generate_embedding, find_match
    
    try:
        if ',' in image_data: header, encoded = image_data.split(',', 1)
        else: encoded = image_data
            
        img_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        target_embedding = generate_embedding(img)
        if not target_embedding:
            return jsonify({'success': False, 'message': 'No face detected'})
            
        # Find match among ALL students (or optimize to filter by class if needed)
        # For now, match against all to allow students from other sections to be identified if present
        all_students = Student.query.all()
        match, score = find_match(target_embedding, all_students)
        
        if match:
            # Check if student is in the roster for this session (optional enforcement)
            # For now, we allow marking anyone, but maybe warn if not in roster?
            
            # Mark attendance
            existing = Attendance.query.filter_by(student_id=match.id, session_id=active_session.id).first()
            if not existing:
                attendance = Attendance(
                    student_id=match.id,
                    session_id=active_session.id,
                    status='Present',
                    marked_by_face_recognition=True
                )
                db.session.add(attendance)
            else:
                existing.status = 'Present'
                existing.marked_by_face_recognition = True
                existing.timestamp = datetime.utcnow()
                
            db.session.commit()
            
            return jsonify({
                'success': True,
                'identified': True,
                'student_id': match.id,
                'name': match.full_name,
                'roll_number': match.roll_number,
                'score': float(score),
                'message': f"Marked Present: {match.full_name}"
            })
        else:
            return jsonify({'success': False, 'message': 'Unknown Face'})
            
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@teacher_bp.route('/scan_faces_batch', methods=['POST'])
@login_required
def scan_faces_batch():
    """
    Scan frame for MULTIPLE faces and mark attendance
    
    Multi-face recognition endpoint for classroom scenarios.
    Implements zero-false-positive policy:
    - HIGH confidence matches (distance < 0.30) are auto-marked present
    - MEDIUM confidence matches (0.30-0.40) go to review pending
    - LOW confidence faces are ignored
    
    Returns:
        JSON with auto_marked students, needs_review students, and stats
    """
    if current_user.role != 'teacher':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    active_session = Session.query.filter(
        Session.teacher_id == current_user.id,
        Session.status == 'active'
    ).first()
    
    if not active_session:
        return jsonify({'success': False, 'message': 'No active session'}), 400

    data = request.get_json()
    image_data = data.get('image')
    skip_student_ids = data.get('skip_student_ids', [])  # Students pending review - don't auto-mark
    
    if not image_data:
        return jsonify({'success': False, 'message': 'No image data'}), 400
        
    import base64
    import numpy as np
    import cv2
    from utils.face_recognition import generate_embeddings_multi, find_matches_batch
    
    try:
        # Decode image
        if ',' in image_data:
            header, encoded = image_data.split(',', 1)
        else:
            encoded = image_data
            
        img_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'success': False, 'message': 'Invalid image data'})
        
        # Step 1: Generate embeddings for all detected faces
        multi_result = generate_embeddings_multi(img)
        
        if not multi_result['success']:
            return jsonify({
                'success': False,
                'message': multi_result.get('error', 'No faces detected'),
                'total_detected': multi_result.get('total_detected', 0),
                'rejected': multi_result.get('rejected_count', 0)
            })
        
        # Step 2: Match embeddings against enrolled students
        all_students = Student.query.all()
        match_result = find_matches_batch(multi_result['faces'], all_students)
        
        # Step 3: Auto-mark HIGH confidence matches (EXCEPT those pending review)
        auto_marked = []
        for match in match_result['auto_mark']:
            student_id = match['student_id']
            
            # Skip students that are pending review in frontend
            if student_id in skip_student_ids:
                continue
            
            # Check if already marked in this session
            existing = Attendance.query.filter_by(
                student_id=student_id,
                session_id=active_session.id
            ).first()
            
            if not existing:
                attendance = Attendance(
                    student_id=student_id,
                    session_id=active_session.id,
                    status='Present',
                    marked_by_face_recognition=True
                )
                db.session.add(attendance)
                auto_marked.append({
                    'student_id': student_id,
                    'name': match['student_name'],
                    'roll_number': match['roll_number'],
                    'confidence': round(1 - match['distance'], 2)  # Convert distance to confidence
                })
            elif existing.status != 'Present':
                existing.status = 'Present'
                existing.marked_by_face_recognition = True
                existing.timestamp = datetime.utcnow()
                auto_marked.append({
                    'student_id': student_id,
                    'name': match['student_name'],
                    'roll_number': match['roll_number'],
                    'confidence': round(1 - match['distance'], 2)
                })
        
        db.session.commit()
        
        # Step 4: Prepare review pending items (MEDIUM confidence)
        # Also skip students already in review queue
        needs_review = []
        for match in match_result['needs_review']:
            if match['student_id'] not in skip_student_ids:
                needs_review.append({
                    'student_id': match['student_id'],
                    'name': match['student_name'],
                    'roll_number': match['roll_number'],
                    'confidence': round(1 - match['distance'], 2),
                    'reason': 'Medium confidence - please verify'
                })
        
        return jsonify({
            'success': True,
            'auto_marked': auto_marked,
            'needs_review': needs_review,
            'stats': {
                'total_detected': multi_result['total_detected'],
                'quality_rejected': multi_result['rejected_count'],
                'matched': len(auto_marked),
                'pending_review': len(needs_review),
                'no_match': match_result['no_match_count'],
                'processing_time_ms': round(multi_result['processing_time_ms'], 1)
            }
        })
            
    except Exception as e:
        db.session.rollback()
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'message': str(e)}), 500

@teacher_bp.route('/confirm_review', methods=['POST'])
@login_required
def confirm_review():
    """
    Confirm or reject a student from the review pending list
    
    Called when teacher manually confirms/rejects a medium-confidence match.
    """
    if current_user.role != 'teacher':
        return jsonify({'success': False}), 403
    
    data = request.get_json()
    session_id = data.get('session_id')
    student_id = data.get('student_id')
    action = data.get('action')  # 'confirm' or 'reject'
    
    if not all([session_id, student_id, action]):
        return jsonify({'success': False, 'message': 'Missing data'}), 400
    
    session = Session.query.get_or_404(session_id)
    if session.teacher_id != current_user.id:
        return jsonify({'success': False}), 403
    
    try:
        if action == 'confirm':
            # Mark student as present
            existing = Attendance.query.filter_by(
                student_id=student_id,
                session_id=session.id
            ).first()
            
            if existing:
                existing.status = 'Present'
                existing.timestamp = datetime.utcnow()
            else:
                attendance = Attendance(
                    student_id=student_id,
                    session_id=session.id,
                    status='Present',
                    marked_by_face_recognition=True
                )
                db.session.add(attendance)
            
            db.session.commit()
            return jsonify({'success': True, 'action': 'confirmed'})
        else:
            # Reject - just acknowledge (don't mark as present)
            return jsonify({'success': True, 'action': 'rejected'})
            
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500

@teacher_bp.route('/update_attendance_batch', methods=['POST'])
@login_required
def update_attendance_batch():
    """Handle manual batch updates from the live view"""
    if current_user.role != 'teacher': return jsonify({'success': False}), 403
    
    data = request.get_json()
    session_id = data.get('session_id')
    updates = data.get('updates') # List of {student_id, status}
    
    session = Session.query.get_or_404(session_id)
    if session.teacher_id != current_user.id: return jsonify({'success': False}), 403
    
    try:
        for update in updates:
            student_id = update.get('student_id')
            status = update.get('status')
            
            existing = Attendance.query.filter_by(student_id=student_id, session_id=session.id).first()
            if existing:
                existing.status = status
                existing.timestamp = datetime.utcnow()
                existing.marked_by_face_recognition = False
            else:
                new_att = Attendance(
                    student_id=student_id,
                    session_id=session.id,
                    status=status,
                    marked_by_face_recognition=False
                )
                db.session.add(new_att)
        
        db.session.commit()
        return jsonify({'success': True})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500

@teacher_bp.route('/mark_attendance', methods=['POST'])
@login_required
def mark_attendance():
    """Handle single student attendance update via AJAX"""
    if current_user.role != 'teacher': return jsonify({'success': False}), 403
    
    data = request.get_json()
    session_id = data.get('session_id')
    student_id = data.get('student_id')
    status = data.get('status')
    
    if not all([session_id, student_id, status]):
        return jsonify({'success': False, 'message': 'Missing data'}), 400
        
    session = Session.query.get_or_404(session_id)
    if session.teacher_id != current_user.id: return jsonify({'success': False}), 403
    
    try:
        existing = Attendance.query.filter_by(student_id=student_id, session_id=session.id).first()
        if existing:
            existing.status = status
            existing.timestamp = datetime.utcnow()
            # If manually changed, we might want to keep the flag or reset it. 
            # Usually manual override implies human verification.
            existing.marked_by_face_recognition = False 
        else:
            new_att = Attendance(
                student_id=student_id,
                session_id=session.id,
                status=status,
                marked_by_face_recognition=False
            )
            db.session.add(new_att)
            
        db.session.commit()
        return jsonify({'success': True})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500

# ============================================================================
# REPORTING ROUTES
# ============================================================================

@teacher_bp.route('/reports_page')
@login_required
def reports_page():
    """Render the reports page"""
    if current_user.role != 'teacher': return redirect(url_for('auth.login'))
    
    classes = Class.query.filter_by(teacher_id=current_user.id).all()
    return render_template('reports.html', classes=classes)

@teacher_bp.route('/report')
@login_required
def report():
    """Generate Excel report of attendance with optional filtering"""
    if current_user.role != 'teacher':
        return redirect(url_for('auth.login'))
    
    
    # Parse query parameters for filtering
    session_id = request.args.get('session_id', type=int)
    start_date_str = request.args.get('start_date')
    end_date_str = request.args.get('end_date')
    class_name = request.args.get('class_name')
    
    # Build query for sessions
    query = Session.query.filter_by(teacher_id=current_user.id)
    
    # Apply filters
    if session_id:
        query = query.filter_by(id=session_id)
    if class_name:
        query = query.filter_by(class_name=class_name)
    if start_date_str:
        try:
            start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
            query = query.filter(Session.start_time >= start_date)
        except ValueError:
            pass
    if end_date_str:
        try:
            end_date = datetime.strptime(end_date_str, '%Y-%m-%d')
            # Add one day to include the entire end_date
            from datetime import timedelta
            end_date = end_date + timedelta(days=1)
            query = query.filter(Session.start_time < end_date)
        except ValueError:
            pass
    
    sessions = query.all()
    
    if not sessions:
        flash('No sessions found matching the filter criteria', 'warning')
        return redirect(url_for('teacher.dashboard'))
    
    # Collect attendance data
    data = []
    student_stats = {}  # For calculating attendance percentages
    
    for session in sessions:
        for record in session.attendance_records:
            student_id = record.student.id
            
            # Track stats for percentage calculation
            if student_id not in student_stats:
                student_stats[student_id] = {
                    'name': record.student.full_name,
                    'roll': record.student.roll_number,
                    'present': 0,
                    'total': 0
                }
            
            student_stats[student_id]['total'] += 1
            if record.status == 'Present':
                student_stats[student_id]['present'] += 1
            
            data.append({
                'Session ID': session.id,
                'Class': session.class_name,
                'Subject': session.subject,
                'Session Date': session.start_time.strftime('%Y-%m-%d'),
                'Session Time': session.start_time.strftime('%H:%M:%S'),
                'Student Name': record.student.full_name,
                'Roll Number': record.student.roll_number,
                'Status': record.status,
                'Face Recognition': 'Yes' if record.marked_by_face_recognition else 'No',
                'Marked At': record.timestamp.strftime('%Y-%m-%d %H:%M:%S')
            })
    
    if not data:
        flash('No attendance records found', 'warning')
        return redirect(url_for('teacher.dashboard'))
    
    # Create attendance percentage summary
    summary_data = []
    for student_id, stats in student_stats.items():
        percentage = (stats['present'] / stats['total'] * 100) if stats['total'] > 0 else 0
        summary_data.append({
            'Student Name': stats['name'],
            'Roll Number': stats['roll'],
            'Total Sessions': stats['total'],
            'Present': stats['present'],
            'Absent': stats['total'] - stats['present'],
            'Attendance %': f"{percentage:.1f}%"
        })
    
    # Create Excel file with multiple sheets
    df_records = pd.DataFrame(data)
    df_summary = pd.DataFrame(summary_data).sort_values('Student Name')
    
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df_records.to_excel(writer, index=False, sheet_name='Attendance Records')
        df_summary.to_excel(writer, index=False, sheet_name='Summary Statistics')
    output.seek(0)
    
    # Generate filename with filter info
    filter_info = []
    if session_id:
        filter_info.append(f"session{session_id}")
    if class_name:
        filter_info.append(class_name.replace(' ', '_'))
    if start_date_str:
        filter_info.append(f"from{start_date_str}")
    if end_date_str:
        filter_info.append(f"to{end_date_str}")
    
    filter_suffix = '_' + '_'.join(filter_info) if filter_info else ''
    filename = f"attendance_report{filter_suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    
    return send_file(output, download_name=filename, as_attachment=True)


