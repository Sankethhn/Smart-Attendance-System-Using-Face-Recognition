from extensions import db
from flask_login import UserMixin
from datetime import datetime

# Association table for Student-Class Many-to-Many relationship
student_classes = db.Table('student_classes',
    db.Column('student_id', db.Integer, db.ForeignKey('student.id'), primary_key=True),
    db.Column('class_id', db.Integer, db.ForeignKey('class.id'), primary_key=True)
)

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(50), nullable=False, index=True)  # 'admin', 'teacher', 'student'
    must_change_password = db.Column(db.Boolean, default=False)  # Force password change on first login
    
    # Relationship to sessions taught by this teacher
    sessions = db.relationship('Session', backref='teacher', lazy=True, foreign_keys='Session.teacher_id')
    # Relationship to classes created by this teacher
    classes = db.relationship('Class', backref='teacher', lazy=True)

class Class(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False, index=True)  # e.g., "CS-101"
    section = db.Column(db.String(50), nullable=True)  # e.g., "A"
    teacher_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    students = db.relationship('Student', secondary=student_classes, lazy='subquery',
        backref=db.backref('enrolled_classes', lazy=True))
    sessions = db.relationship('Session', backref='course_class', lazy=True)

class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    roll_number = db.Column(db.String(50), unique=True, nullable=False, index=True)
    full_name = db.Column(db.String(100), nullable=False, index=True)
    email = db.Column(db.String(100), unique=True, nullable=False, index=True)
    photos_path = db.Column(db.String(200), nullable=True)  # Path to folder or JSON list of paths
    embedding = db.Column(db.Text, nullable=True)  # JSON string of 512-D vector (legacy - average)
    class_name = db.Column(db.String(100), nullable=True, index=True)  # Legacy field
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationship to multiple embeddings
    embeddings = db.relationship('StudentEmbedding', backref='student', lazy='dynamic',
                                  cascade='all, delete-orphan')


class StudentEmbedding(db.Model):
    """
    Stores multiple embeddings per student for better recognition accuracy.
    Each embedding represents a different angle/lighting condition.
    """
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False, index=True)
    embedding = db.Column(db.LargeBinary, nullable=False)  # Binary numpy array (faster than JSON)
    quality_score = db.Column(db.Float, default=1.0)  # Quality assessment score
    angle = db.Column(db.String(20), nullable=True)  # 'front', 'left', 'right', 'up', 'down'
    is_normalized = db.Column(db.Boolean, default=True)  # Whether L2 normalized
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        db.Index('ix_student_embedding_lookup', 'student_id', 'quality_score'),
    )

class Session(db.Model):
    """
    Represents a class session for attendance tracking.
    Each session belongs to a teacher and has a specific class/subject.
    """
    id = db.Column(db.Integer, primary_key=True)
    teacher_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    class_id = db.Column(db.Integer, db.ForeignKey('class.id'), nullable=True, index=True)
    class_name = db.Column(db.String(100), nullable=False, index=True)
    subject = db.Column(db.String(100), nullable=False)
    start_time = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)
    end_time = db.Column(db.DateTime, nullable=True)
    status = db.Column(db.String(20), nullable=False, default='active', index=True)
    notes = db.Column(db.Text, nullable=True)
    paused_at = db.Column(db.DateTime, nullable=True)
    
    # Timetable integration
    timetable_entry_id = db.Column(db.Integer, db.ForeignKey('timetable_entry.id'), nullable=True, index=True)
    substitute_teacher_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)  # If someone else is taking the class
    
    # Relationships
    attendance_records = db.relationship('Attendance', backref='session', lazy=True, cascade='all, delete-orphan')
    
    def __repr__(self):
        return f'<Session {self.class_name} - {self.subject} at {self.start_time}>'
    
    @property
    def duration_minutes(self):
        """Calculate session duration in minutes"""
        if self.end_time and self.start_time:
            delta = self.end_time - self.start_time
            return int(delta.total_seconds() / 60)
        return None
    
    @property
    def total_present(self):
        """Count students marked present in this session"""
        return sum(1 for record in self.attendance_records if record.status == 'Present')
    
    @property
    def total_absent(self):
        """Count students marked absent in this session"""
        return sum(1 for record in self.attendance_records if record.status == 'Absent')

class Attendance(db.Model):
    """
    Individual attendance record linking a student to a session.
    Prevents duplicate attendance records for same student in same session.
    """
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False, index=True)
    session_id = db.Column(db.Integer, db.ForeignKey('session.id'), nullable=False, index=True)
    status = db.Column(db.String(20), nullable=False, index=True)  # 'Present', 'Absent'
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    marked_by_face_recognition = db.Column(db.Boolean, default=False)
    
    # Relationships
    student = db.relationship('Student', backref=db.backref('attendance_records', lazy=True))
    
    # Unique constraint to prevent duplicate attendance
    __table_args__ = (
        db.UniqueConstraint('student_id', 'session_id', name='uq_student_session'),
    )
    
    def __repr__(self):
        return f'<Attendance {self.student.full_name} - {self.status} in Session {self.session_id}>'


# ============================================================================
# AUDIT LOGGING
# ============================================================================

class AuditLog(db.Model):
    """
    Tracks user actions for security and compliance.
    Actions: LOGIN, LOGOUT, MARK_ATTENDANCE, EDIT_STUDENT, DELETE_STUDENT, etc.
    """
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True, index=True)
    username = db.Column(db.String(150), nullable=True)  # Cached for deleted users
    action = db.Column(db.String(50), nullable=False, index=True)
    details = db.Column(db.Text, nullable=True)  # JSON or plain text
    ip_address = db.Column(db.String(50), nullable=True)
    user_agent = db.Column(db.String(200), nullable=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationship
    user = db.relationship('User', backref=db.backref('audit_logs', lazy=True))
    
    def __repr__(self):
        return f'<AuditLog {self.action} by {self.username} at {self.timestamp}>'
    
    @staticmethod
    def log(action, user=None, details=None, ip_address=None, user_agent=None):
        """Helper method to create audit log entry"""
        log_entry = AuditLog(
            user_id=user.id if user else None,
            username=user.username if user else 'System',
            action=action,
            details=details,
            ip_address=ip_address,
            user_agent=user_agent
        )
        db.session.add(log_entry)
        # Don't commit here - let the caller handle transaction
        return log_entry


# ============================================================================
# TIMETABLE SYSTEM
# ============================================================================

class Subject(db.Model):
    """
    Master list of subjects that can be taught.
    Example: Machine Learning (M23BCA501), Data Science (M23BCA503)
    """
    id = db.Column(db.Integer, primary_key=True)
    code = db.Column(db.String(20), unique=True, nullable=False)  # "M23BCA501"
    short_name = db.Column(db.String(10), nullable=False, index=True)  # "ML"
    full_name = db.Column(db.String(100), nullable=False)  # "Machine Learning"
    is_lab = db.Column(db.Boolean, default=False)  # True for lab subjects
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationship to timetable entries
    timetable_entries = db.relationship('TimetableEntry', backref='subject', lazy=True)
    
    def __repr__(self):
        return f'<Subject {self.short_name}: {self.full_name}>'


class TimeSlot(db.Model):
    """
    Defines period timings for the timetable.
    Example: Session 1 (9:00-10:00), Tea Break (11:00-11:15)
    """
    id = db.Column(db.Integer, primary_key=True)
    slot_number = db.Column(db.Integer, nullable=False)  # 1, 2, 3, etc.
    start_time = db.Column(db.Time, nullable=False)  # 09:00
    end_time = db.Column(db.Time, nullable=False)  # 10:00
    is_break = db.Column(db.Boolean, default=False)  # True for tea/lunch break
    label = db.Column(db.String(30), nullable=True)  # "Session 1", "Tea Break"
    
    # Relationship to timetable entries
    timetable_entries = db.relationship('TimetableEntry', backref='time_slot', lazy=True)
    
    def __repr__(self):
        return f'<TimeSlot {self.slot_number}: {self.start_time}-{self.end_time}>'
    
    @property
    def display_time(self):
        """Return formatted time string like '9:00 AM - 10:00 AM'"""
        return f"{self.start_time.strftime('%I:%M %p')} - {self.end_time.strftime('%I:%M %p')}"


class TimetableEntry(db.Model):
    """
    Links a subject to a time slot on a specific day.
    This is the actual timetable schedule.
    """
    id = db.Column(db.Integer, primary_key=True)
    day_of_week = db.Column(db.Integer, nullable=False, index=True)  # 0=Mon, 1=Tue, ..., 5=Sat
    time_slot_id = db.Column(db.Integer, db.ForeignKey('time_slot.id'), nullable=False, index=True)
    subject_id = db.Column(db.Integer, db.ForeignKey('subject.id'), nullable=False, index=True)
    teacher_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    room_number = db.Column(db.String(20), nullable=True)  # "427"
    section_name = db.Column(db.String(50), nullable=True)  # "5th Sem AI"
    is_active = db.Column(db.Boolean, default=True)  # Can deactivate without deleting
    
    # Relationship to teacher
    teacher = db.relationship('User', backref=db.backref('timetable_entries', lazy=True))
    
    # Unique constraint: one subject per time slot per day
    __table_args__ = (
        db.UniqueConstraint('day_of_week', 'time_slot_id', name='uq_day_timeslot'),
    )
    
    def __repr__(self):
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
        day_name = days[self.day_of_week] if self.day_of_week < 6 else 'Sun'
        return f'<TimetableEntry {day_name} {self.time_slot.label}: {self.subject.short_name}>'
    
    @staticmethod
    def get_current_entry():
        """
        Get the timetable entry for the current time.
        Returns None if no class is scheduled now (break time or outside hours).
        """
        from datetime import datetime
        now = datetime.now()
        current_day = now.weekday()  # 0=Mon, 6=Sun
        current_time = now.time()
        
        # Find time slot that contains current time
        time_slot = TimeSlot.query.filter(
            TimeSlot.start_time <= current_time,
            TimeSlot.end_time > current_time,
            TimeSlot.is_break == False
        ).first()
        
        if not time_slot:
            return None
        
        # Find timetable entry for this day and slot
        entry = TimetableEntry.query.filter_by(
            day_of_week=current_day,
            time_slot_id=time_slot.id,
            is_active=True
        ).first()
        
        return entry
    
    @staticmethod
    def get_today_schedule(teacher_id=None):
        """
        Get all timetable entries for today.
        Optionally filter by teacher.
        """
        from datetime import datetime
        current_day = datetime.now().weekday()
        
        query = TimetableEntry.query.filter_by(
            day_of_week=current_day,
            is_active=True
        ).join(TimeSlot).order_by(TimeSlot.slot_number)
        
        if teacher_id:
            query = query.filter(TimetableEntry.teacher_id == teacher_id)
        
        return query.all()

