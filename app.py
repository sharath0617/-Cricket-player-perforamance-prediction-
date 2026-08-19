from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import wraps
from email.message import EmailMessage
import os
from pathlib import Path
import random
import re
import smtplib
from typing import Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_sqlalchemy import SQLAlchemy
from sklearn.ensemble import RandomForestRegressor
from squad_allocator import CoachRequirements, FranchiseSquadAllocator


BASE_DIR = Path(__file__).parent.resolve()
DB_PATH = BASE_DIR / "cric_ai.db"
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-this-secret-key"
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{DB_PATH.as_posix()}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAIL_SERVER"] = os.getenv("MAIL_SERVER", "")
app.config["MAIL_PORT"] = int(os.getenv("MAIL_PORT", "587"))
app.config["MAIL_USERNAME"] = os.getenv("MAIL_USERNAME", "")
app.config["MAIL_PASSWORD"] = os.getenv("MAIL_PASSWORD", "")
app.config["MAIL_USE_TLS"] = os.getenv("MAIL_USE_TLS", "true").lower() == "true"
app.config["MAIL_USE_SSL"] = os.getenv("MAIL_USE_SSL", "false").lower() == "true"
app.config["MAIL_FROM"] = os.getenv("MAIL_FROM", app.config["MAIL_USERNAME"] or "no-reply@ipl-ai.local")

db = SQLAlchemy(app)

IPL_2025_FRANCHISES = ["CSK", "MI", "RCB", "KKR", "SRH", "RR", "DC", "PBKS", "GT", "LSG"]
VALID_ROLES = ("admin", "coach", "player")
PUBLIC_REGISTER_ROLES = ("coach", "player")
PLAYER_SPECIALIST_ROLES = ("Batter", "Wicket Keeper", "All Rounder", "Fast Bowler", "Spinner")
SQUAD_ROLE_QUOTA = {
    "Batter": 4,
    "Wicket Keeper": 2,
    "All Rounder": 3,
    "Fast Bowler": 4,
    "Spinner": 2,
}
PLAYING_XI_ROLE_QUOTA = {
    "Batter": 3,
    "Wicket Keeper": 1,
    "All Rounder": 2,
    "Fast Bowler": 3,
    "Spinner": 2,
}
ALLOCATION_FRANCHISES = ("RCB", "CSK", "MI")
EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PASSWORD_PATTERN = re.compile(r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[^A-Za-z0-9]).{8,}$")
PHONE_PATTERN = re.compile(r"^\+?[0-9]{10,15}$")


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(120), unique=True, nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=True)
    password = db.Column(db.String(120), nullable=False)
    role = db.Column(db.String(20), nullable=False)
    display_name = db.Column(db.String(120), nullable=False)
    coach_team = db.Column(db.String(20), nullable=False, default="Unassigned")
    phone_number = db.Column(db.String(20), nullable=True)
    age = db.Column(db.Integer, nullable=True)
    date_of_birth = db.Column(db.Date, nullable=True)
    otp_code = db.Column(db.String(10), nullable=True)
    otp_expires_at = db.Column(db.DateTime, nullable=True)


class PlayerProfile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), unique=True, nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    franchise = db.Column(db.String(20), nullable=False, default="Unassigned")
    player_role = db.Column(db.String(30), nullable=False, default="Unassigned")
    bcci_profile_link = db.Column(db.String(500), nullable=True)

    user = db.relationship("User", foreign_keys=[user_id])
    coach = db.relationship("User", foreign_keys=[coach_id])


class MatchRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    player_profile_id = db.Column(db.Integer, db.ForeignKey("player_profile.id"), nullable=False)
    match_date = db.Column(db.Date, nullable=False)
    matches_played = db.Column(db.Integer, nullable=False)
    runs_scored = db.Column(db.Integer, nullable=False)
    balls_faced = db.Column(db.Integer, nullable=False)
    overs_bowled = db.Column(db.Float, nullable=False, default=0.0)
    strike_rate = db.Column(db.Float, nullable=False)
    wickets_taken = db.Column(db.Integer, nullable=False)
    runs_conceded = db.Column(db.Integer, nullable=False, default=0)
    economy_rate = db.Column(db.Float, nullable=False)
    batting_average = db.Column(db.Float, nullable=False, default=0.0)
    recent_form = db.Column(db.Float, nullable=False, default=0.0)
    performance_score = db.Column(db.Float, nullable=False, default=0.0)
    performance_label = db.Column(db.String(20), nullable=False, default="Poor")

    player_profile = db.relationship("PlayerProfile", backref="match_records")


class TrainingNote(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    player_profile_id = db.Column(db.Integer, db.ForeignKey("player_profile.id"), nullable=False)
    note = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    coach = db.relationship("User")
    player_profile = db.relationship("PlayerProfile", backref="training_notes")


class ActivityLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    actor = db.Column(db.String(120), nullable=False)
    action = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)


class Fixture(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    home_team = db.Column(db.String(20), nullable=False)
    away_team = db.Column(db.String(20), nullable=False)
    fixture_date = db.Column(db.Date, nullable=False)
    venue = db.Column(db.String(200), nullable=False)
    status = db.Column(db.String(40), nullable=False, default="Scheduled")


class Notification(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    recipient_user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    fixture_id = db.Column(db.Integer, db.ForeignKey("fixture.id"), nullable=True)
    message = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    is_read = db.Column(db.Boolean, nullable=False, default=False)

    recipient = db.relationship("User")
    fixture = db.relationship("Fixture")


def role_required(*roles):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            uid = session.get("user_id")
            role = session.get("role")
            if not uid or role not in roles:
                return redirect(url_for("login"))
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def add_activity(actor: str, action: str) -> None:
    db.session.add(ActivityLog(actor=actor, action=action))
    db.session.commit()


def normalize_role(value: str) -> str:
    role = (value or "").strip().lower()
    if role not in VALID_ROLES:
        return "player"
    return role


def normalize_public_role(value: str) -> str:
    role = (value or "").strip().lower()
    if role not in PUBLIC_REGISTER_ROLES:
        return "player"
    return role


def normalize_email(value: str) -> str:
    return (value or "").strip().lower()


def normalize_phone(value: str) -> str:
    raw = (value or "").strip()
    cleaned = re.sub(r"[\s\-()]", "", raw)
    return cleaned


def is_valid_phone(value: str) -> bool:
    return bool(PHONE_PATTERN.fullmatch(value))


def parse_date_of_birth(value: str) -> Optional[date]:
    raw = (value or "").strip()
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError:
        return None


def calculate_age_from_dob(dob: date) -> int:
    today = date.today()
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def normalize_franchise(value: Optional[str]) -> str:
    candidate = (value or "").strip().upper()
    if candidate in IPL_2025_FRANCHISES:
        return candidate
    return "Unassigned"


def normalize_player_role(value: Optional[str]) -> str:
    candidate = (value or "").strip().lower()
    for role in PLAYER_SPECIALIST_ROLES:
        if role.lower() == candidate:
            return role
    return "Unassigned"


def sync_player_assignments() -> None:
    changed = False
    profiles = PlayerProfile.query.all()
    for profile in profiles:
        current = normalize_franchise(profile.franchise)
        if profile.coach_id:
            coach_team = normalize_franchise(profile.coach.coach_team if profile.coach else None)
            if current == "Unassigned" and coach_team != "Unassigned":
                profile.franchise = coach_team
                changed = True
            elif profile.franchise != current:
                profile.franchise = current
                changed = True
        else:
            if current != "Unassigned":
                profile.franchise = "Unassigned"
                changed = True
            elif profile.franchise != "Unassigned":
                profile.franchise = "Unassigned"
                changed = True
    if changed:
        db.session.commit()


def get_user_notifications(user_id: int, limit: int = 10) -> List[Notification]:
    return (
        Notification.query.filter_by(recipient_user_id=user_id)
        .order_by(Notification.created_at.desc())
        .limit(limit)
        .all()
    )


def get_unread_notifications(user_id: int, limit: int = 5) -> List[Notification]:
    return (
        Notification.query.filter_by(recipient_user_id=user_id, is_read=False)
        .order_by(Notification.created_at.desc())
        .limit(limit)
        .all()
    )


def mark_notifications_as_read(user_id: int) -> int:
    updated = (
        Notification.query.filter_by(recipient_user_id=user_id, is_read=False).update(
            {"is_read": True}, synchronize_session=False
        )
    )
    if updated:
        db.session.commit()
    return updated


def create_fixture_notifications(fixture: Fixture) -> int:
    fixture_teams = [fixture.home_team, fixture.away_team]
    coach_ids = [
        c.id for c in User.query.filter_by(role="coach").all() if normalize_franchise(c.coach_team) in fixture_teams
    ]
    player_user_ids = [
        p.user_id for p in PlayerProfile.query.filter(PlayerProfile.franchise.in_(fixture_teams)).all()
    ]
    recipient_ids = sorted(set(coach_ids + player_user_ids))
    if not recipient_ids:
        return 0

    fixture_date = fixture.fixture_date.strftime("%Y-%m-%d")
    message = (
        f"Upcoming fixture: {fixture.home_team} vs {fixture.away_team} on {fixture_date} at {fixture.venue}. "
        f"Status: {fixture.status}."
    )
    for recipient_id in recipient_ids:
        db.session.add(
            Notification(
                recipient_user_id=recipient_id,
                fixture_id=fixture.id,
                message=message,
            )
        )
    db.session.commit()
    return len(recipient_ids)


def create_broadcast_notifications(message: str) -> int:
    recipients = User.query.filter(User.role.in_(["coach", "player"])).all()
    if not recipients:
        return 0
    for user in recipients:
        db.session.add(Notification(recipient_user_id=user.id, message=message))
    db.session.commit()
    return len(recipients)


def generate_otp() -> str:
    return f"{random.randint(100000, 999999)}"


def send_login_otp_email(to_email: str, display_name: str, otp: str) -> bool:
    mail_server = app.config.get("MAIL_SERVER")
    mail_port = app.config.get("MAIL_PORT")
    mail_username = app.config.get("MAIL_USERNAME")
    mail_password = app.config.get("MAIL_PASSWORD")
    mail_use_tls = app.config.get("MAIL_USE_TLS", True)
    mail_use_ssl = app.config.get("MAIL_USE_SSL", False)
    mail_from = app.config.get("MAIL_FROM")

    if not mail_server:
        return False

    msg = EmailMessage()
    msg["Subject"] = "Your IPL Player Performance Predictor Login OTP"
    msg["From"] = mail_from
    msg["To"] = to_email
    msg.set_content(
        f"Hello {display_name},\n\n"
        f"Your OTP is: {otp}\n"
        "This OTP is valid for 5 minutes.\n\n"
        "If you did not request this login, please ignore this email."
    )

    try:
        if mail_use_ssl:
            with smtplib.SMTP_SSL(mail_server, mail_port, timeout=15) as smtp:
                if mail_username and mail_password:
                    smtp.login(mail_username, mail_password)
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(mail_server, mail_port, timeout=15) as smtp:
                smtp.ehlo()
                if mail_use_tls:
                    smtp.starttls()
                    smtp.ehlo()
                if mail_username and mail_password:
                    smtp.login(mail_username, mail_password)
                smtp.send_message(msg)
        return True
    except Exception:
        app.logger.exception("Failed to send login OTP email")
        return False


def validate_registration(
    username: str,
    email: str,
    password: str,
    confirm_password: str,
    display_name: str,
    role: str,
    phone_number: str = "",
    date_of_birth_value: str = "",
) -> List[str]:
    errors = []

    if len(username) < 3 or not re.fullmatch(r"[a-zA-Z0-9_]+", username):
        errors.append("Username must be at least 3 characters and use only letters, numbers, or underscore.")
    if not display_name or len(display_name) < 2:
        errors.append("Display name must be at least 2 characters.")
    if not EMAIL_PATTERN.match(email):
        errors.append("Enter a valid email address.")
    if not PASSWORD_PATTERN.match(password):
        errors.append(
            "Password must be 8+ characters and include uppercase, lowercase, number, and special character."
        )
    if password != confirm_password:
        errors.append("Password and confirm password do not match.")
    if role not in VALID_ROLES:
        errors.append("Select a valid role.")
    if role in PUBLIC_REGISTER_ROLES:
        if not phone_number:
            errors.append("Phone number is required for player/coach registration.")
        elif not is_valid_phone(phone_number):
            errors.append("Enter a valid phone number (10-15 digits, optional + prefix).")

    if role in ("player", "coach"):
        dob = parse_date_of_birth(date_of_birth_value)
        if not date_of_birth_value:
            errors.append("Date of birth is required.")
        elif not dob:
            errors.append("Enter date of birth in YYYY-MM-DD format.")
        elif dob > date.today():
            errors.append("Date of birth cannot be in the future.")

        computed_age = calculate_age_from_dob(dob) if dob else None
        if computed_age is not None:
            if role == "player" and computed_age >= 40:
                errors.append("Player age should be below 40 years.")
            if role == "coach" and computed_age > 60:
                errors.append("Coach age should be 60 years or below.")

    return errors


def ensure_schema_updates() -> None:
    columns = {row[1] for row in db.session.execute(db.text("PRAGMA table_info(user)")).all()}
    if "email" not in columns:
        db.session.execute(db.text("ALTER TABLE user ADD COLUMN email VARCHAR(255)"))
        db.session.commit()
    if "coach_team" not in columns:
        db.session.execute(db.text("ALTER TABLE user ADD COLUMN coach_team VARCHAR(20) DEFAULT 'Unassigned'"))
        db.session.commit()
    if "phone_number" not in columns:
        db.session.execute(db.text("ALTER TABLE user ADD COLUMN phone_number VARCHAR(20)"))
        db.session.commit()
    if "age" not in columns:
        db.session.execute(db.text("ALTER TABLE user ADD COLUMN age INTEGER"))
        db.session.commit()
    if "date_of_birth" not in columns:
        db.session.execute(db.text("ALTER TABLE user ADD COLUMN date_of_birth DATE"))
        db.session.commit()
    if "otp_code" not in columns:
        db.session.execute(db.text("ALTER TABLE user ADD COLUMN otp_code VARCHAR(10)"))
        db.session.commit()
    if "otp_expires_at" not in columns:
        db.session.execute(db.text("ALTER TABLE user ADD COLUMN otp_expires_at DATETIME"))
        db.session.commit()

    player_profile_columns = {row[1] for row in db.session.execute(db.text("PRAGMA table_info(player_profile)")).all()}
    if "player_role" not in player_profile_columns:
        db.session.execute(db.text("ALTER TABLE player_profile ADD COLUMN player_role VARCHAR(30) DEFAULT 'Unassigned'"))
        db.session.commit()

    match_columns = {row[1] for row in db.session.execute(db.text("PRAGMA table_info(match_record)")).all()}
    if "overs_bowled" not in match_columns:
        db.session.execute(db.text("ALTER TABLE match_record ADD COLUMN overs_bowled FLOAT DEFAULT 0"))
        db.session.commit()
    if "runs_conceded" not in match_columns:
        db.session.execute(db.text("ALTER TABLE match_record ADD COLUMN runs_conceded INTEGER DEFAULT 0"))
        db.session.commit()
    if "batting_average" not in match_columns:
        db.session.execute(db.text("ALTER TABLE match_record ADD COLUMN batting_average FLOAT DEFAULT 0"))
        db.session.commit()
    if "recent_form" not in match_columns:
        db.session.execute(db.text("ALTER TABLE match_record ADD COLUMN recent_form FLOAT DEFAULT 0"))
        db.session.commit()
    if "performance_score" not in match_columns:
        db.session.execute(db.text("ALTER TABLE match_record ADD COLUMN performance_score FLOAT DEFAULT 0"))
        db.session.commit()
    if "performance_label" not in match_columns:
        db.session.execute(db.text("ALTER TABLE match_record ADD COLUMN performance_label VARCHAR(20) DEFAULT 'Poor'"))
        db.session.commit()

    notification_columns = {row[1] for row in db.session.execute(db.text("PRAGMA table_info(notification)")).all()}
    if "is_read" not in notification_columns:
        db.session.execute(db.text("ALTER TABLE notification ADD COLUMN is_read BOOLEAN DEFAULT 0"))
        db.session.commit()


def ensure_user_emails() -> None:
    used = {u.email for u in User.query.filter(User.email.isnot(None)).all() if u.email}
    pending = User.query.filter((User.email.is_(None)) | (User.email == "")).all()
    for user in pending:
        base = f"{user.username}@cric.local"
        candidate = base
        counter = 1
        while candidate in used:
            counter += 1
            candidate = f"{user.username}{counter}@cric.local"
        user.email = candidate
        used.add(candidate)
    if pending:
        db.session.commit()


def ensure_default_admin() -> None:
    admin_username = "Venkat"
    admin_password = "Chala123@999"
    admin_email = "venkat@cric.local"
    admin_display_name = "Venkat"

    existing_admin = User.query.filter_by(role="admin").first()
    if existing_admin:
        existing_admin.username = admin_username
        existing_admin.password = admin_password
        existing_admin.display_name = admin_display_name
        if not existing_admin.email:
            existing_admin.email = admin_email
        db.session.commit()
        return

    admin = User(
        username=admin_username,
        email=admin_email,
        password=admin_password,
        role="admin",
        display_name=admin_display_name,
    )
    db.session.add(admin)
    db.session.commit()
    add_activity("System", "Auto-created default admin account")


def init_database() -> None:
    db.create_all()
    ensure_schema_updates()
    ensure_user_emails()
    ensure_default_admin()
    sync_player_assignments()


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def performance_label_from_score(performance_score: float) -> str:
    if performance_score > 70:
        return "Good"
    if performance_score > 40:
        return "Average"
    return "Poor"


def calculate_player_performance(
    player_profile_id: int,
    runs_scored: int,
    balls_faced: int,
    wickets_taken: int,
    overs_bowled: float,
) -> Dict[str, object]:
    history = (
        MatchRecord.query.filter_by(player_profile_id=player_profile_id)
        .order_by(MatchRecord.match_date.desc(), MatchRecord.id.desc())
        .all()
    )
    total_previous_runs = sum(r.runs_scored for r in history)
    matches_played = len(history) + 1
    total_runs = total_previous_runs + runs_scored

    strike_rate = round(safe_div(runs_scored, balls_faced) * 100, 2)
    batting_average = round(safe_div(total_runs, matches_played), 2)

    # Coach inputs only batting and wicket basics; use runs_scored as a consistent proxy for runs_conceded.
    runs_conceded = max(runs_scored, 0)
    economy_rate = round(safe_div(runs_conceded, overs_bowled), 2)

    recent_runs = [runs_scored] + [r.runs_scored for r in history[:4]]
    recent_form = round(safe_div(sum(recent_runs), len(recent_runs)), 2)

    performance_score = round((0.4 * strike_rate) + (0.3 * batting_average) - (0.3 * economy_rate), 2)
    performance_label = performance_label_from_score(performance_score)

    return {
        "matches_played": matches_played,
        "runs_scored": runs_scored,
        "balls_faced": balls_faced,
        "wickets_taken": wickets_taken,
        "overs_bowled": overs_bowled,
        "runs_conceded": runs_conceded,
        "strike_rate": strike_rate,
        "batting_average": batting_average,
        "economy_rate": economy_rate,
        "recent_form": recent_form,
        "performance_score": performance_score,
        "performance_label": performance_label,
    }


def create_match_record(
    player_profile_id: int,
    match_date: date,
    runs_scored: int,
    balls_faced: int,
    wickets_taken: int,
    overs_bowled: float,
) -> MatchRecord:
    calculated = calculate_player_performance(
        player_profile_id=player_profile_id,
        runs_scored=runs_scored,
        balls_faced=balls_faced,
        wickets_taken=wickets_taken,
        overs_bowled=overs_bowled,
    )
    record = MatchRecord(
        player_profile_id=player_profile_id,
        match_date=match_date,
        matches_played=int(calculated["matches_played"]),
        runs_scored=int(calculated["runs_scored"]),
        balls_faced=int(calculated["balls_faced"]),
        overs_bowled=float(calculated["overs_bowled"]),
        strike_rate=float(calculated["strike_rate"]),
        wickets_taken=int(calculated["wickets_taken"]),
        runs_conceded=int(calculated["runs_conceded"]),
        economy_rate=float(calculated["economy_rate"]),
        batting_average=float(calculated["batting_average"]),
        recent_form=float(calculated["recent_form"]),
        performance_score=float(calculated["performance_score"]),
        performance_label=str(calculated["performance_label"]),
    )
    db.session.add(record)
    db.session.commit()
    return record


def serialize_match_record(record: MatchRecord) -> Dict[str, object]:
    return {
        "id": record.id,
        "date": record.match_date.strftime("%Y-%m-%d"),
        "matches_played": record.matches_played,
        "runs": record.runs_scored,
        "balls_faced": record.balls_faced,
        "overs_bowled": record.overs_bowled,
        "strike_rate": record.strike_rate,
        "batting_average": record.batting_average,
        "wickets": record.wickets_taken,
        "runs_conceded": record.runs_conceded,
        "economy_rate": record.economy_rate,
        "recent_form": record.recent_form,
        "performance_score": record.performance_score,
        "performance_label": record.performance_label,
    }


def build_training_dataset() -> pd.DataFrame:
    rows = (
        db.session.query(
            MatchRecord.matches_played,
            MatchRecord.runs_scored,
            MatchRecord.balls_faced,
            MatchRecord.overs_bowled,
            MatchRecord.strike_rate,
            MatchRecord.wickets_taken,
            MatchRecord.economy_rate,
        )
        .all()
    )

    if not rows:
        return pd.DataFrame(
            columns=[
                "matches_played",
                "runs_scored",
                "balls_faced",
                "overs_bowled",
                "strike_rate",
                "wickets_taken",
                "economy_rate",
            ]
        )

    return pd.DataFrame(
        rows,
        columns=[
            "matches_played",
            "runs_scored",
            "balls_faced",
            "overs_bowled",
            "strike_rate",
            "wickets_taken",
            "economy_rate",
        ],
    )


def predict_for_player(player_profile_id: int) -> Dict[str, float]:
    dataset = build_training_dataset()
    player_history = (
        MatchRecord.query.filter_by(player_profile_id=player_profile_id)
        .order_by(MatchRecord.match_date.desc())
        .all()
    )
    if dataset.empty or not player_history:
        return {"runs": 0.0, "strike_rate": 0.0, "wickets": 0.0}

    latest = player_history[0]
    features = [
        "matches_played",
        "runs_scored",
        "balls_faced",
        "overs_bowled",
        "strike_rate",
        "wickets_taken",
        "economy_rate",
    ]
    X = dataset[features]

    latest_vector = pd.DataFrame(
        [
            {
                "matches_played": latest.matches_played,
                "runs_scored": latest.runs_scored,
                "balls_faced": latest.balls_faced,
                "overs_bowled": latest.overs_bowled,
                "strike_rate": latest.strike_rate,
                "wickets_taken": latest.wickets_taken,
                "economy_rate": latest.economy_rate,
            }
        ]
    )

    model_runs = RandomForestRegressor(n_estimators=120, random_state=42)
    model_sr = RandomForestRegressor(n_estimators=120, random_state=42)
    model_wickets = RandomForestRegressor(n_estimators=120, random_state=42)

    model_runs.fit(X, dataset["runs_scored"])
    model_sr.fit(X, dataset["strike_rate"])
    model_wickets.fit(X, dataset["wickets_taken"])

    predicted_runs = float(model_runs.predict(latest_vector)[0])
    predicted_sr = float(model_sr.predict(latest_vector)[0])
    predicted_wickets = float(model_wickets.predict(latest_vector)[0])

    return {
        "runs": round(predicted_runs, 2),
        "strike_rate": round(predicted_sr, 2),
        "wickets": round(predicted_wickets, 2),
    }


def aggregate_player_stats(player_profile_id: int) -> Dict[str, object]:
    records = (
        MatchRecord.query.filter_by(player_profile_id=player_profile_id)
        .order_by(MatchRecord.match_date.asc(), MatchRecord.id.asc())
        .all()
    )
    if not records:
        return {
            "total_runs": 0,
            "avg_strike_rate": 0,
            "avg_batting_average": 0,
            "total_wickets": 0,
            "avg_economy": 0,
            "avg_recent_form": 0,
            "avg_performance_score": 0,
            "latest_performance_label": "Poor",
            "matches": 0,
        }

    total_runs = sum(r.runs_scored for r in records)
    avg_sr = sum(r.strike_rate for r in records) / len(records)
    avg_batting = sum(r.batting_average for r in records) / len(records)
    total_wickets = sum(r.wickets_taken for r in records)
    avg_economy = sum(r.economy_rate for r in records) / len(records)
    avg_recent_form = sum(r.recent_form for r in records) / len(records)
    avg_score = sum(r.performance_score for r in records) / len(records)
    latest_label = records[-1].performance_label

    return {
        "total_runs": total_runs,
        "avg_strike_rate": round(avg_sr, 2),
        "avg_batting_average": round(avg_batting, 2),
        "total_wickets": total_wickets,
        "avg_economy": round(avg_economy, 2),
        "avg_recent_form": round(avg_recent_form, 2),
        "avg_performance_score": round(avg_score, 2),
        "latest_performance_label": latest_label,
        "matches": len(records),
    }


def serialize_match_history(player_profile_id: int) -> List[Dict[str, object]]:
    history = (
        MatchRecord.query.filter_by(player_profile_id=player_profile_id)
        .order_by(MatchRecord.match_date.asc())
        .all()
    )
    return [serialize_match_record(h) for h in history]


def validate_t20_match_inputs(
    runs_scored: int,
    balls_faced: int,
    wickets_taken: int,
    overs_bowled: float,
) -> Optional[str]:
    if runs_scored < 0 or balls_faced < 0 or wickets_taken < 0 or overs_bowled < 0:
        return "Stats cannot be negative."
    if balls_faced > 120:
        return "Balls faced cannot exceed 120 in a 20-over innings."
    if overs_bowled > 4:
        return "A player cannot bowl more than 4 overs in T20."
    if wickets_taken > 10:
        return "Wickets taken cannot exceed 10."
    if balls_faced == 0 and runs_scored > 0:
        return "Runs cannot be greater than 0 when balls faced is 0."
    if balls_faced > 0 and runs_scored > (balls_faced * 6):
        return "Runs scored is not logically valid for the given balls faced."
    if overs_bowled == 0 and wickets_taken > 0:
        return "Wickets cannot be greater than 0 when overs bowled is 0."
    return None


def last_five_performance(player_profile_id: int) -> Dict[str, float]:
    recent = (
        MatchRecord.query.filter_by(player_profile_id=player_profile_id)
        .order_by(MatchRecord.match_date.desc(), MatchRecord.id.desc())
        .limit(5)
        .all()
    )
    if not recent:
        return {"avg_performance": 0.0, "avg_runs": 0.0, "avg_wickets": 0.0, "matches_considered": 0}

    size = len(recent)
    return {
        "avg_performance": round(sum(r.performance_score for r in recent) / size, 2),
        "avg_runs": round(sum(r.runs_scored for r in recent) / size, 2),
        "avg_wickets": round(sum(r.wickets_taken for r in recent) / size, 2),
        "matches_considered": size,
    }


def squad_role_counts(players: List[PlayerProfile]) -> Dict[str, int]:
    counts = {role: 0 for role in PLAYER_SPECIALIST_ROLES}
    for profile in players:
        role = normalize_player_role(profile.player_role)
        if role in counts:
            counts[role] += 1
    return counts


def build_squad_status(players: List[PlayerProfile]) -> Dict[str, object]:
    counts = squad_role_counts(players)
    shortages = {role: max(SQUAD_ROLE_QUOTA[role] - counts.get(role, 0), 0) for role in PLAYER_SPECIALIST_ROLES}
    excess = {role: max(counts.get(role, 0) - SQUAD_ROLE_QUOTA[role], 0) for role in PLAYER_SPECIALIST_ROLES}
    total_players = len(players)
    total_target = sum(SQUAD_ROLE_QUOTA.values())
    return {
        "counts": counts,
        "shortages": shortages,
        "excess": excess,
        "total_players": total_players,
        "total_target": total_target,
        "is_complete": total_players == total_target and all(shortages[r] == 0 and excess[r] == 0 for r in shortages),
    }


def predict_playing_xi(player_cards: List[Dict[str, object]]) -> List[Dict[str, object]]:
    selected: List[Dict[str, object]] = []
    used_ids = set()

    for role, slots in PLAYING_XI_ROLE_QUOTA.items():
        role_pool = [c for c in player_cards if c["role"] == role]
        role_pool.sort(key=lambda item: item["last_five"]["avg_performance"], reverse=True)
        for candidate in role_pool[:slots]:
            profile_id = candidate["profile"].id
            if profile_id not in used_ids:
                used_ids.add(profile_id)
                selected.append(candidate)

    if len(selected) < 11:
        remaining = [c for c in player_cards if c["profile"].id not in used_ids]
        remaining.sort(key=lambda item: item["last_five"]["avg_performance"], reverse=True)
        for candidate in remaining:
            selected.append(candidate)
            used_ids.add(candidate["profile"].id)
            if len(selected) == 11:
                break

    selected.sort(key=lambda item: item["last_five"]["avg_performance"], reverse=True)
    return selected[:11]


def build_admin_context() -> Dict[str, object]:
    sync_player_assignments()
    players = PlayerProfile.query.all()
    coaches = User.query.filter_by(role="coach").all()
    admins = User.query.filter_by(role="admin").all()
    logs = ActivityLog.query.order_by(ActivityLog.timestamp.desc()).limit(12).all()
    visible_credentials = (
        User.query.filter(User.role.in_(["coach", "player"])).order_by(User.role.asc(), User.username.asc()).all()
    )
    fixtures = Fixture.query.order_by(Fixture.fixture_date.asc(), Fixture.id.desc()).all()

    franchise_distribution = {f: 0 for f in IPL_2025_FRANCHISES}
    unassigned = 0
    for p in players:
        if p.franchise in franchise_distribution:
            franchise_distribution[p.franchise] += 1
        else:
            unassigned += 1

    predictions_overview = []
    for p in players:
        pred = predict_for_player(p.id)
        predictions_overview.append(
            {
                "name": p.user.display_name,
                "runs": pred["runs"],
                "strike_rate": pred["strike_rate"],
                "wickets": pred["wickets"],
                "profile_id": p.id,
                "coach": p.coach.display_name if p.coach else "Unassigned",
                "franchise": p.franchise,
            }
        )

    return {
        "players": players,
        "coaches": coaches,
        "admins": admins,
        "logs": logs,
        "total_players": len(players),
        "active_coaches": len(coaches),
        "total_admins": len(admins),
        "franchise_distribution": franchise_distribution,
        "unassigned": unassigned,
        "predictions_overview": predictions_overview,
        "franchises": IPL_2025_FRANCHISES,
        "visible_credentials": visible_credentials,
        "fixtures": fixtures,
        "latest_updates": logs,
    }


def parse_csv_tags(raw: str) -> List[str]:
    return [item.strip().lower() for item in (raw or "").split(",") if item.strip()]


def parse_int_field(form_key: str, default: int = 0, minimum: int = 0, maximum: int = 20) -> int:
    try:
        value = int(request.form.get(form_key, default))
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def parse_float_field(form_key: str, default: float = 1.0, minimum: float = 0.0, maximum: float = 5.0) -> float:
    try:
        value = float(request.form.get(form_key, default))
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def profile_to_allocator_role(profile: PlayerProfile) -> str:
    role = normalize_player_role(profile.player_role)
    if role == "Batter":
        return "batsman"
    if role == "Wicket Keeper":
        return "wicketkeeper"
    if role == "All Rounder":
        return "all-rounder"
    if role in ("Fast Bowler", "Spinner"):
        return "bowler"
    return "batsman"


def derive_player_skill_tags(profile: PlayerProfile, stats: Dict[str, object]) -> List[str]:
    tags = set()
    role = normalize_player_role(profile.player_role)
    avg_sr = float(stats.get("avg_strike_rate", 0))
    avg_eco = float(stats.get("avg_economy", 0))
    form = float(stats.get("avg_recent_form", 0))
    matches = int(stats.get("matches", 0))

    if role == "Batter":
        if avg_sr >= 145:
            tags.add("aggressive batsman")
        if form >= 45:
            tags.add("finisher")
        tags.add("power hitter")
    if role == "Wicket Keeper":
        tags.add("finisher")
    if role == "Fast Bowler":
        tags.add("death-over specialist")
        tags.add("yorker specialist")
        if avg_eco <= 7.5:
            tags.add("swing bowler")
    if role == "Spinner":
        tags.add("spinner")
    if role == "All Rounder":
        tags.add("finisher")
    if matches < 25:
        tags.add("young talent")
    else:
        tags.add("experienced anchor")

    return sorted(tags)


def default_allocation_requirements() -> Dict[str, Dict[str, object]]:
    return {
        "RCB": {
            "batsman": 5,
            "bowler": 4,
            "all_rounder": 3,
            "wicketkeeper": 1,
            "preferred_tags": "aggressive batsman, finisher, power hitter, death-over specialist",
            "experience": "balanced",
            "priority_strike_rate": 1.4,
            "priority_economy": 0.8,
            "priority_consistency": 1.2,
        },
        "CSK": {
            "batsman": 4,
            "bowler": 5,
            "all_rounder": 3,
            "wicketkeeper": 1,
            "preferred_tags": "spinner, experienced anchor, swing bowler",
            "experience": "experienced",
            "priority_strike_rate": 1.0,
            "priority_economy": 1.4,
            "priority_consistency": 1.3,
        },
        "MI": {
            "batsman": 5,
            "bowler": 4,
            "all_rounder": 3,
            "wicketkeeper": 1,
            "preferred_tags": "young talent, death-over specialist, yorker specialist, power hitter",
            "experience": "young",
            "priority_strike_rate": 1.3,
            "priority_economy": 1.1,
            "priority_consistency": 1.1,
        },
    }


def process_admin_action(action: str, actor: str) -> None:
    if action == "add_coach":
        username = request.form.get("username", "").strip().lower()
        display_name = request.form.get("display_name", "").strip()
        email = normalize_email(request.form.get("email", ""))
        phone_number = normalize_phone(request.form.get("phone_number", ""))
        date_of_birth_value = request.form.get("date_of_birth", "").strip()
        password = request.form.get("password", "").strip()
        coach_team = request.form.get("coach_team", "Unassigned").strip().upper()
        if coach_team not in IPL_2025_FRANCHISES:
            coach_team = "Unassigned"

        errors = validate_registration(
            username=username,
            email=email,
            password=password,
            confirm_password=password,
            display_name=display_name,
            role="coach",
            phone_number=phone_number,
            date_of_birth_value=date_of_birth_value,
        )
        if User.query.filter_by(username=username).first():
            errors.append("Username already exists")
        if User.query.filter_by(email=email).first():
            errors.append("Email already exists")
        if User.query.filter_by(phone_number=phone_number).first():
            errors.append("Phone number already exists")

        if errors:
            for error in errors:
                flash(error)
            return

        coach_dob = parse_date_of_birth(date_of_birth_value)
        user = User(
            username=username,
            email=email,
            password=password,
            role="coach",
            display_name=display_name,
            coach_team=coach_team,
            phone_number=phone_number,
            age=calculate_age_from_dob(coach_dob) if coach_dob else None,
            date_of_birth=coach_dob,
        )
        db.session.add(user)
        db.session.commit()
        add_activity(actor, f"Added coach {user.display_name} ({coach_team})")
        flash("Coach created")
        return

    if action == "update_coach_team":
        coach_id = int(request.form.get("coach_id", 0))
        coach_team = normalize_franchise(request.form.get("coach_team", "Unassigned"))
        coach = User.query.get(coach_id)
        if not coach or coach.role != "coach":
            flash("Invalid coach selected")
            return
        coach.coach_team = coach_team
        if coach_team != "Unassigned":
            affected = PlayerProfile.query.filter_by(coach_id=coach_id).all()
            for profile in affected:
                profile.franchise = coach_team
        db.session.commit()
        add_activity(actor, f"Updated coach team: {coach.display_name} -> {coach_team}")
        flash("Coach team updated")
        return

    if action == "add_fixture":
        home_team = request.form.get("home_team", "").strip().upper()
        away_team = request.form.get("away_team", "").strip().upper()
        fixture_date_raw = request.form.get("fixture_date", "").strip()
        venue = request.form.get("venue", "").strip()
        status = request.form.get("status", "Scheduled").strip() or "Scheduled"

        if home_team not in IPL_2025_FRANCHISES or away_team not in IPL_2025_FRANCHISES:
            flash("Select valid IPL teams")
            return
        if home_team == away_team:
            flash("Home and away teams must be different")
            return
        if not venue:
            flash("Venue is required")
            return
        try:
            fixture_date = datetime.strptime(fixture_date_raw, "%Y-%m-%d").date()
        except ValueError:
            flash("Enter a valid fixture date")
            return

        fixture = Fixture(
            home_team=home_team,
            away_team=away_team,
            fixture_date=fixture_date,
            venue=venue,
            status=status,
        )
        db.session.add(fixture)
        db.session.commit()
        notification_count = create_fixture_notifications(fixture)
        add_activity(
            actor,
            f"Scheduled fixture {home_team} vs {away_team} on {fixture_date} and notified {notification_count} users",
        )
        flash("Fixture added")
        return

    if action == "broadcast_update":
        info_message = request.form.get("info_message", "").strip()
        if not info_message:
            flash("Enter an update message before sending.")
            return
        message = f"Admin update: {info_message}"
        notified = create_broadcast_notifications(message)
        add_activity(actor, f"Broadcast update to {notified} users")
        flash(f"Update sent to {notified} users.")
        return


@app.route("/")
def index():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    selected_role = normalize_role(request.args.get("role", "player"))
    show_otp_form = False
    prefilled_email = ""
    prefilled_username = ""

    if request.method == "POST":
        selected_role = normalize_role(request.form.get("role", "player"))
        if selected_role == "admin":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "").strip()
            prefilled_username = username

            user = User.query.filter_by(username=username, password=password, role="admin").first()
            if not user:
                flash("Invalid admin credentials.")
                return render_template(
                    "login.html",
                    selected_role=selected_role,
                    show_otp_form=False,
                    prefilled_email="",
                    prefilled_username=prefilled_username,
                )

            session["user_id"] = user.id
            session["role"] = user.role
            session["display_name"] = user.display_name
            add_activity(user.display_name, "Logged in")
            return redirect(url_for("dashboard"))

        action = request.form.get("action", "request_otp").strip()
        email = normalize_email(request.form.get("email", ""))
        otp_code = request.form.get("otp_code", "").strip()
        prefilled_email = email

        if not EMAIL_PATTERN.match(email):
            flash("Enter a valid email address.")
            return render_template(
                "login.html",
                selected_role=selected_role,
                show_otp_form=show_otp_form,
                prefilled_email=prefilled_email,
            )

        user = User.query.filter_by(email=email, role=selected_role).first()
        if not user:
            flash("No account found for this email and selected role.")
            return render_template(
                "login.html",
                selected_role=selected_role,
                show_otp_form=show_otp_form,
                prefilled_email=prefilled_email,
            )

        if action == "request_otp":
            generated_otp = generate_otp()
            sent = send_login_otp_email(user.email, user.display_name, generated_otp)
            if sent:
                user.otp_code = generated_otp
                user.otp_expires_at = datetime.utcnow() + timedelta(minutes=5)
                db.session.commit()
                show_otp_form = True
                flash("OTP sent to your email.")
            else:
                user.otp_code = None
                user.otp_expires_at = None
                db.session.commit()
                show_otp_form = False
                flash("Unable to send OTP email right now. Please try again later.")
            return render_template(
                "login.html",
                selected_role=selected_role,
                show_otp_form=show_otp_form,
                prefilled_email=prefilled_email,
            )

        if action == "verify_otp":
            show_otp_form = True
            if not otp_code:
                flash("Enter the OTP.")
                return render_template(
                    "login.html",
                    selected_role=selected_role,
                    show_otp_form=show_otp_form,
                    prefilled_email=prefilled_email,
                )
            if not user.otp_code or not user.otp_expires_at:
                flash("Please request a new OTP.")
                return render_template(
                    "login.html",
                    selected_role=selected_role,
                    show_otp_form=show_otp_form,
                    prefilled_email=prefilled_email,
                )
            if datetime.utcnow() > user.otp_expires_at:
                user.otp_code = None
                user.otp_expires_at = None
                db.session.commit()
                flash("OTP expired. Request a new OTP.")
                return render_template(
                    "login.html",
                    selected_role=selected_role,
                    show_otp_form=show_otp_form,
                    prefilled_email=prefilled_email,
                )
            if otp_code != user.otp_code:
                flash("Invalid OTP.")
                return render_template(
                    "login.html",
                    selected_role=selected_role,
                    show_otp_form=show_otp_form,
                    prefilled_email=prefilled_email,
                )

            user.otp_code = None
            user.otp_expires_at = None
            db.session.commit()
            session["user_id"] = user.id
            session["role"] = user.role
            session["display_name"] = user.display_name
            add_activity(user.display_name, "Logged in with OTP")
            return redirect(url_for("dashboard"))

        flash("Invalid login action.")

    return render_template(
        "login.html",
        selected_role=selected_role,
        show_otp_form=show_otp_form,
        prefilled_email=prefilled_email,
        prefilled_username=prefilled_username,
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    selected_role = normalize_public_role(request.args.get("role", "player"))

    if request.method == "POST":
        selected_role = normalize_public_role(request.form.get("role", "player"))
        username = request.form.get("username", "").strip().lower()
        display_name = request.form.get("display_name", "").strip()
        email = normalize_email(request.form.get("email", ""))
        phone_number = normalize_phone(request.form.get("phone_number", ""))
        date_of_birth_value = request.form.get("date_of_birth", "").strip()
        password = request.form.get("password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()

        errors = validate_registration(
            username=username,
            email=email,
            password=password,
            confirm_password=confirm_password,
            display_name=display_name,
            role=selected_role,
            phone_number=phone_number,
            date_of_birth_value=date_of_birth_value,
        )

        if User.query.filter_by(username=username).first():
            errors.append("Username already exists.")
        if User.query.filter_by(email=email).first():
            errors.append("Email already exists.")
        if User.query.filter_by(phone_number=phone_number).first():
            errors.append("Phone number already exists.")

        if errors:
            for error in errors:
                flash(error)
            return render_template("register.html", selected_role=selected_role)

        user_dob = parse_date_of_birth(date_of_birth_value)
        user = User(
            username=username,
            email=email,
            password=password,
            role=selected_role,
            display_name=display_name,
            phone_number=phone_number,
            age=calculate_age_from_dob(user_dob) if user_dob else None,
            date_of_birth=user_dob,
        )
        db.session.add(user)
        db.session.flush()

        if selected_role == "player":
            db.session.add(
                PlayerProfile(
                    user_id=user.id,
                    franchise="Unassigned",
                    player_role="Unassigned",
                    bcci_profile_link="https://www.bcci.tv/",
                )
            )

        db.session.commit()
        session["user_id"] = user.id
        session["role"] = user.role
        session["display_name"] = user.display_name
        add_activity(user.display_name, f"Registered and logged in as {selected_role}")
        flash("Registration successful. You are now logged in.")
        return redirect(url_for("dashboard"))

    return render_template("register.html", selected_role=selected_role)


@app.route("/logout")
def logout():
    if session.get("display_name"):
        add_activity(session["display_name"], "Logged out")
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@role_required("admin", "coach", "player")
def dashboard():
    role = session["role"]
    if role == "admin":
        return redirect(url_for("admin_dashboard"))
    if role == "coach":
        return redirect(url_for("coach_dashboard"))
    return redirect(url_for("player_dashboard"))


@app.route("/admin", methods=["GET"])
@role_required("admin")
def admin_dashboard():
    return render_template("admin_dashboard.html", **build_admin_context())


@app.route("/admin/squad", methods=["GET", "POST"])
@role_required("admin")
def admin_squad():
    if request.method == "POST":
        process_admin_action(request.form.get("action"), session.get("display_name", "Admin"))
        return redirect(url_for("admin_squad"))
    return render_template("admin_squad.html", **build_admin_context())


@app.route("/admin/assignments", methods=["GET", "POST"])
@role_required("admin")
def admin_assignments():
    if request.method == "POST":
        process_admin_action(request.form.get("action"), session.get("display_name", "Admin"))
        return redirect(url_for("admin_assignments"))
    return render_template("admin_assignments.html", **build_admin_context())


@app.route("/admin/credentials", methods=["GET"])
@role_required("admin")
def admin_credentials():
    return render_template("admin_credentials.html", **build_admin_context())


@app.route("/admin/activity", methods=["GET"])
@role_required("admin")
def admin_activity():
    return render_template("admin_activity.html", **build_admin_context())


@app.route("/admin/allocation", methods=["GET", "POST"])
@role_required("admin")
def admin_allocation():
    requirements = default_allocation_requirements()
    allocation_output = None
    lucky_spin_results: List[Dict[str, object]] = []
    strength_scores = None
    season_simulation = None

    if request.method == "POST":
        seed = parse_int_field("seed", default=7, minimum=1, maximum=99999)
        allocator = FranchiseSquadAllocator(seed=seed)

        for franchise in ALLOCATION_FRANCHISES:
            prefix = franchise.lower()
            requirements[franchise] = {
                "batsman": parse_int_field(f"{prefix}_batsman", default=requirements[franchise]["batsman"]),
                "bowler": parse_int_field(f"{prefix}_bowler", default=requirements[franchise]["bowler"]),
                "all_rounder": parse_int_field(
                    f"{prefix}_all_rounder", default=requirements[franchise]["all_rounder"]
                ),
                "wicketkeeper": parse_int_field(
                    f"{prefix}_wicketkeeper", default=requirements[franchise]["wicketkeeper"]
                ),
                "preferred_tags": request.form.get(
                    f"{prefix}_preferred_tags", str(requirements[franchise]["preferred_tags"])
                ).strip(),
                "experience": request.form.get(f"{prefix}_experience", str(requirements[franchise]["experience"])).strip(),
                "priority_strike_rate": parse_float_field(f"{prefix}_priority_strike_rate", default=1.0),
                "priority_economy": parse_float_field(f"{prefix}_priority_economy", default=1.0),
                "priority_consistency": parse_float_field(f"{prefix}_priority_consistency", default=1.0),
            }

            req = requirements[franchise]
            allocator.set_coach_requirements(
                franchise,
                coach_name=f"{franchise} Coach",
                requirements=CoachRequirements(
                    min_roles={
                        "batsman": int(req["batsman"]),
                        "bowler": int(req["bowler"]),
                        "all-rounder": int(req["all_rounder"]),
                        "wicketkeeper": int(req["wicketkeeper"]),
                    },
                    preferred_types=set(parse_csv_tags(str(req["preferred_tags"]))),
                    preferred_skills=set(parse_csv_tags(str(req["preferred_tags"]))),
                    experience_preference=str(req["experience"]),
                    performance_priority={
                        "strike_rate": float(req["priority_strike_rate"]),
                        "economy": float(req["priority_economy"]),
                        "consistency": float(req["priority_consistency"]),
                    },
                ),
            )

        profiles = (
            PlayerProfile.query.join(User, PlayerProfile.user_id == User.id)
            .filter(User.role == "player")
            .order_by(PlayerProfile.id.asc())
            .all()
        )
        for profile in profiles:
            stats = aggregate_player_stats(profile.id)
            allocator.register_player(
                name=profile.user.display_name if profile.user else f"Player-{profile.id}",
                role=profile_to_allocator_role(profile),
                skills=derive_player_skill_tags(profile, stats),
                matches_played=int(stats.get("matches", 0)),
                runs=int(stats.get("total_runs", 0)),
                wickets=int(stats.get("total_wickets", 0)),
                strike_rate=float(stats.get("avg_strike_rate", 0)),
                economy=float(stats.get("avg_economy", 0)),
                recent_form_score=float(stats.get("avg_recent_form", 0)),
            )

        try:
            allocator.team_allocation()
            allocation_output = allocator.final_squad_display()
            lucky_spin_results = [
                {"player": item.player_name, "contenders": item.contenders, "winner": item.winner}
                for item in allocator.lucky_spin_results
            ]
            strength_scores = allocator.team_strength_scores()
            season_simulation = allocator.simulate_season_winner(simulations=1000)
            flash("Auto allocation completed successfully.")
        except ValueError as exc:
            flash(str(exc))

    return render_template(
        "admin_allocation.html",
        requirements=requirements,
        allocation_output=allocation_output,
        lucky_spin_results=lucky_spin_results,
        strength_scores=strength_scores,
        season_simulation=season_simulation,
    )


@app.route("/coach", methods=["GET", "POST"])
@role_required("coach")
def coach_dashboard():
    coach_id = session["user_id"]
    coach = User.query.get(coach_id)
    sync_player_assignments()

    if request.method == "POST":
        action = request.form.get("action")
        if action == "add_note":
            player_profile_id = int(request.form.get("player_profile_id", 0))
            note_text = request.form.get("note", "").strip()
            profile = PlayerProfile.query.get(player_profile_id)
            if profile and profile.coach_id == coach_id and note_text:
                db.session.add(
                    TrainingNote(
                        coach_id=coach_id,
                        player_profile_id=player_profile_id,
                        note=note_text,
                    )
                )
                db.session.commit()
                add_activity(coach.display_name, f"Added training note for {profile.user.display_name}")
                flash("Training note added")
        if action == "delete_note":
            note_id = int(request.form.get("note_id", 0))
            note = TrainingNote.query.get(note_id)
            if not note:
                flash("Note not found")
            else:
                profile = PlayerProfile.query.get(note.player_profile_id)
                if not profile or profile.coach_id != coach_id:
                    flash("You do not have permission to delete this note")
                else:
                    player_name = profile.user.display_name
                    db.session.delete(note)
                    db.session.commit()
                    add_activity(coach.display_name, f"Deleted training note for {player_name}")
                    flash("Training note deleted")
        if action == "claim_player":
            player_profile_id = int(request.form.get("player_profile_id", 0))
            profile = PlayerProfile.query.get(player_profile_id)
            selected_franchise = normalize_franchise(request.form.get("franchise"))
            selected_player_role = normalize_player_role(request.form.get("player_role"))
            current_players = (
                PlayerProfile.query.join(User, PlayerProfile.user_id == User.id)
                .filter(PlayerProfile.coach_id == coach_id, User.role == "player")
                .all()
            )
            current_counts = squad_role_counts(current_players)
            coach_default_team = normalize_franchise(coach.coach_team)
            if selected_franchise == "Unassigned":
                selected_franchise = coach_default_team

            if not profile:
                flash("Invalid player selected")
            elif profile.coach_id is not None:
                flash("Player is already assigned to a coach")
            elif selected_franchise == "Unassigned":
                flash("Select a valid franchise before adding player to your team")
            elif selected_player_role == "Unassigned":
                flash("Select a valid player role for squad composition.")
            elif len(current_players) >= sum(SQUAD_ROLE_QUOTA.values()):
                flash("Your squad already has 15 players. Release someone before adding a new player.")
            elif current_counts.get(selected_player_role, 0) >= SQUAD_ROLE_QUOTA[selected_player_role]:
                flash(f"{selected_player_role} quota is already full for your 15-player squad.")
            else:
                profile.coach_id = coach_id
                profile.franchise = selected_franchise
                profile.player_role = selected_player_role
                db.session.commit()
                add_activity(
                    coach.display_name,
                    f"Assigned player {profile.user.display_name} to squad ({selected_franchise}, {selected_player_role})",
                )
                flash(f"{profile.user.display_name} assigned to your squad in {selected_franchise}")
        if action == "update_player_franchise":
            player_profile_id = int(request.form.get("player_profile_id", 0))
            selected_franchise = normalize_franchise(request.form.get("franchise"))
            profile = PlayerProfile.query.get(player_profile_id)
            if not profile or profile.coach_id != coach_id:
                flash("Invalid player selection")
            elif selected_franchise == "Unassigned":
                flash("Select a valid franchise")
            else:
                profile.franchise = selected_franchise
                db.session.commit()
                add_activity(
                    coach.display_name,
                    f"Updated franchise for {profile.user.display_name} to {selected_franchise}",
                )
                flash(f"Franchise updated for {profile.user.display_name}")
        if action == "update_player_role":
            player_profile_id = int(request.form.get("player_profile_id", 0))
            selected_player_role = normalize_player_role(request.form.get("player_role"))
            profile = PlayerProfile.query.get(player_profile_id)
            if not profile or profile.coach_id != coach_id:
                flash("Invalid player selection")
            elif selected_player_role == "Unassigned":
                flash("Select a valid role")
            else:
                current_players = (
                    PlayerProfile.query.join(User, PlayerProfile.user_id == User.id)
                    .filter(PlayerProfile.coach_id == coach_id, User.role == "player")
                    .all()
                )
                counts = squad_role_counts(current_players)
                existing_role = normalize_player_role(profile.player_role)
                if existing_role in counts:
                    counts[existing_role] = max(0, counts[existing_role] - 1)
                if counts.get(selected_player_role, 0) >= SQUAD_ROLE_QUOTA[selected_player_role]:
                    flash(f"{selected_player_role} quota is already full.")
                else:
                    profile.player_role = selected_player_role
                    db.session.commit()
                    add_activity(
                        coach.display_name,
                        f"Updated role for {profile.user.display_name} to {selected_player_role}",
                    )
                    flash(f"Role updated for {profile.user.display_name}")
        if action == "release_player":
            player_profile_id = int(request.form.get("player_profile_id", 0))
            profile = PlayerProfile.query.get(player_profile_id)
            if profile and profile.coach_id == coach_id:
                profile.coach_id = None
                profile.franchise = "Unassigned"
                profile.player_role = "Unassigned"
                db.session.commit()
                add_activity(coach.display_name, f"Released player {profile.user.display_name} from squad")
                flash(f"{profile.user.display_name} removed from your squad")
        if action == "add_match":
            player_profile_id = int(request.form.get("player_profile_id", 0))
            profile = PlayerProfile.query.get(player_profile_id)
            if not profile or profile.coach_id != coach_id:
                flash("Invalid player selection")
            else:
                match_date = request.form.get("match_date", "").strip()
                try:
                    parsed_match_date = datetime.strptime(match_date, "%Y-%m-%d").date()
                    runs_scored = int(request.form.get("runs_scored", "0"))
                    balls_faced = int(request.form.get("balls_faced", "0"))
                    wickets_taken = int(request.form.get("wickets_taken", "0"))
                    overs_bowled = float(request.form.get("overs_bowled", "0"))
                except ValueError:
                    flash("Enter valid numeric/date values for match record")
                else:
                    validation_error = validate_t20_match_inputs(
                        runs_scored=runs_scored,
                        balls_faced=balls_faced,
                        wickets_taken=wickets_taken,
                        overs_bowled=overs_bowled,
                    )
                    if validation_error:
                        flash(validation_error)
                    else:
                        create_match_record(
                            player_profile_id=player_profile_id,
                            match_date=parsed_match_date,
                            runs_scored=runs_scored,
                            balls_faced=balls_faced,
                            wickets_taken=wickets_taken,
                            overs_bowled=overs_bowled,
                        )
                        add_activity(coach.display_name, f"Added match record for {profile.user.display_name}")
                        flash("Match record saved. Performance metrics calculated automatically.")
        if action == "delete_match":
            match_id = int(request.form.get("match_id", 0))
            match = MatchRecord.query.get(match_id)
            if not match:
                flash("Match record not found")
            else:
                profile = PlayerProfile.query.get(match.player_profile_id)
                if not profile or profile.coach_id != coach_id:
                    flash("You do not have permission to delete this match record")
                else:
                    player_name = profile.user.display_name
                    db.session.delete(match)
                    db.session.commit()
                    add_activity(coach.display_name, f"Deleted match record for {player_name}")
                    flash("Match record deleted")

    players = (
        PlayerProfile.query.join(User, PlayerProfile.user_id == User.id)
        .filter(PlayerProfile.coach_id == coach_id, User.role == "player")
        .all()
    )
    unassigned_players = (
        PlayerProfile.query.join(User, PlayerProfile.user_id == User.id)
        .filter(PlayerProfile.coach_id.is_(None), User.role == "player")
        .all()
    )
    notifications = get_user_notifications(coach_id)
    unread_notifications = get_unread_notifications(coach_id)
    mark_notifications_as_read(coach_id)

    comparison_ids = request.args.getlist("compare")
    selected_for_comparison = []
    for pid in comparison_ids[:2]:
        profile = PlayerProfile.query.get(int(pid))
        if profile and profile.coach_id == coach_id and profile.user and profile.user.role == "player":
            selected_for_comparison.append(
                {
                    "profile": profile,
                    "role": normalize_player_role(profile.player_role),
                    "stats": aggregate_player_stats(profile.id),
                    "prediction": predict_for_player(profile.id),
                    "last_five": last_five_performance(profile.id),
                }
            )
    compare_mode = len(selected_for_comparison) == 2

    player_cards = []
    for p in players:
        role_name = normalize_player_role(p.player_role)
        player_cards.append(
            {
                "profile": p,
                "role": role_name,
                "stats": aggregate_player_stats(p.id),
                "prediction": predict_for_player(p.id),
                "last_five": last_five_performance(p.id),
                "history": serialize_match_history(p.id),
                "notes": sorted(p.training_notes, key=lambda n: n.created_at, reverse=True),
            }
        )

    squad_status = build_squad_status(players)
    sorted_squad_players = sorted(
        player_cards,
        key=lambda item: item["last_five"]["avg_performance"],
        reverse=True,
    )
    predicted_playing_xi = predict_playing_xi(sorted_squad_players)

    return render_template(
        "coach_dashboard.html",
        player_cards=player_cards,
        sorted_squad_players=sorted_squad_players,
        predicted_playing_xi=predicted_playing_xi,
        squad_status=squad_status,
        unassigned_players=unassigned_players,
        selected_for_comparison=selected_for_comparison,
        comparison_ids=[str(item["profile"].id) for item in selected_for_comparison],
        compare_mode=compare_mode,
        franchises=IPL_2025_FRANCHISES,
        player_roles=PLAYER_SPECIALIST_ROLES,
        squad_role_quota=SQUAD_ROLE_QUOTA,
        coach=coach,
        notifications=notifications,
        unread_notifications=unread_notifications,
    )


@app.route("/player")
@role_required("player")
def player_dashboard():
    user_id = session["user_id"]
    sync_player_assignments()
    profile = PlayerProfile.query.filter_by(user_id=user_id).first_or_404()
    stats = aggregate_player_stats(profile.id)
    prediction = predict_for_player(profile.id)
    notes = (
        TrainingNote.query.filter_by(player_profile_id=profile.id)
        .order_by(TrainingNote.created_at.desc())
        .all()
    )
    history = serialize_match_history(profile.id)
    notifications = get_user_notifications(user_id)
    unread_notifications = get_unread_notifications(user_id)
    mark_notifications_as_read(user_id)

    insights = []
    avg_runs = (stats["total_runs"] / stats["matches"]) if stats["matches"] else 0
    if prediction["runs"] > avg_runs:
        insights.append("Batting form trend is positive. Keep focusing on shot selection under pressure.")
    if prediction["strike_rate"] < 130:
        insights.append("Strike rate can improve with powerplay acceleration drills.")
    if prediction["wickets"] < 1:
        insights.append("Bowling impact can improve through yorker consistency training.")
    if not insights:
        insights.append("Performance trend is stable. Continue current training cadence.")

    return render_template(
        "player_dashboard.html",
        profile=profile,
        stats=stats,
        prediction=prediction,
        notes=notes,
        history=history,
        insights=insights,
        notifications=notifications,
        unread_notifications=unread_notifications,
    )


@app.post("/api/players/<int:player_profile_id>/matches")
@role_required("admin", "coach")
def api_add_match(player_profile_id: int):
    role = session.get("role")
    uid = session.get("user_id")
    profile = PlayerProfile.query.get_or_404(player_profile_id)

    if role == "coach" and profile.coach_id != uid:
        return jsonify({"error": "Forbidden"}), 403

    payload = request.get_json(silent=True) or request.form
    match_date_raw = (payload.get("match_date", "") or "").strip()
    if not match_date_raw:
        return jsonify({"error": "match_date is required (YYYY-MM-DD)"}), 400

    try:
        match_date = datetime.strptime(match_date_raw, "%Y-%m-%d").date()
        runs_scored = int(payload.get("runs_scored", 0))
        balls_faced = int(payload.get("balls_faced", 0))
        wickets_taken = int(payload.get("wickets_taken", 0))
        overs_bowled = float(payload.get("overs_bowled", 0))
    except ValueError:
        return jsonify({"error": "Invalid input types. Use numeric stats and date as YYYY-MM-DD."}), 400

    validation_error = validate_t20_match_inputs(
        runs_scored=runs_scored,
        balls_faced=balls_faced,
        wickets_taken=wickets_taken,
        overs_bowled=overs_bowled,
    )
    if validation_error:
        return jsonify({"error": validation_error}), 400

    record = create_match_record(
        player_profile_id=player_profile_id,
        match_date=match_date,
        runs_scored=runs_scored,
        balls_faced=balls_faced,
        wickets_taken=wickets_taken,
        overs_bowled=overs_bowled,
    )
    actor = session.get("display_name", "System")
    add_activity(actor, f"Added match record via API for {profile.user.display_name}")

    return jsonify({"message": "Match saved and performance calculated", "record": serialize_match_record(record)}), 201


@app.get("/api/predictions/<int:player_profile_id>")
@role_required("admin", "coach", "player")
def api_prediction(player_profile_id: int):
    role = session.get("role")
    uid = session.get("user_id")
    profile = PlayerProfile.query.get_or_404(player_profile_id)

    if role == "player" and profile.user_id != uid:
        return jsonify({"error": "Forbidden"}), 403
    if role == "coach" and profile.coach_id != uid:
        return jsonify({"error": "Forbidden"}), 403

    return jsonify(predict_for_player(player_profile_id))


@app.get("/api/player-history/<int:player_profile_id>")
@role_required("admin", "coach", "player")
def api_player_history(player_profile_id: int):
    role = session.get("role")
    uid = session.get("user_id")
    profile = PlayerProfile.query.get_or_404(player_profile_id)

    if role == "player" and profile.user_id != uid:
        return jsonify({"error": "Forbidden"}), 403
    if role == "coach" and profile.coach_id != uid:
        return jsonify({"error": "Forbidden"}), 403

    return jsonify(serialize_match_history(player_profile_id))


@app.get("/api/players")
@role_required("admin", "coach")
def api_players():
    role = session.get("role")
    uid = session.get("user_id")
    query = PlayerProfile.query
    if role == "coach":
        query = query.filter_by(coach_id=uid)

    players = query.all()
    return jsonify(
        [
            {
                "id": p.id,
                "name": p.user.display_name,
                "coach": p.coach.display_name if p.coach else "Unassigned",
                "coach_team": p.coach.coach_team if p.coach else "Unassigned",
                "franchise": p.franchise,
                "player_role": normalize_player_role(p.player_role),
                "bcci_profile_link": p.bcci_profile_link,
            }
            for p in players
        ]
    )


@app.get("/api/admin/credentials")
@role_required("admin")
def api_admin_credentials():
    users = User.query.filter(User.role.in_(["coach", "player"])).order_by(User.role, User.username).all()
    return jsonify(
        [
            {
                "id": u.id,
                "role": u.role,
                "display_name": u.display_name,
                "username": u.username,
                "email": u.email,
                "password": u.password,
            }
            for u in users
        ]
    )


with app.app_context():
    init_database()


if __name__ == "__main__":
    app.run(debug=True)
