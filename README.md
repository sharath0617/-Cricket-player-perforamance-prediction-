# Cricket AI Performance System

Role-based web app that predicts cricket player performance with machine learning.

## Features

- Admin dashboard
- Add/remove players
- Assign coach and IPL 2025 franchise (`CSK`, `MI`, `RCB`, `KKR`, `SRH`, `RR`, `DC`, `PBKS`, `GT`, `LSG`)
- Monitor activity logs and predictions

- Coach dashboard
- View assigned players
- Compare 2 players side-by-side
- Add training notes
- Visualize trend charts and AI predictions

- Player dashboard
- View personal stats
- View AI prediction (runs, strike rate, wickets)
- View coach feedback and improvement insights

- API endpoints
- `GET /api/players`
- `GET /api/predictions/<player_profile_id>`
- `GET /api/player-history/<player_profile_id>`

## Tech Stack

- Backend: Flask + SQLAlchemy
- Frontend: HTML, CSS, JavaScript, Chart.js
- ML: scikit-learn (RandomForestRegressor)
- DB: SQLite

## Project Structure

- `app.py`
- `templates/`
- `static/`
- `data/player_stats.csv`
- `requirements.txt`

## Run

1. Create and activate virtual environment.
2. Install dependencies.
3. Run app.

```bash
pip install -r requirements.txt
python app.py
```

Open: `http://127.0.0.1:5000`

## Login (OTP via Email)

- All roles (`admin`, `coach`, `player`) login using OTP sent to registered email.
- Select role on login page, enter email, click `Send OTP`, then verify.

### Email setup (SMTP)

Set these environment variables before running:

- `MAIL_SERVER` (example: `smtp.gmail.com`)
- `MAIL_PORT` (example: `587`)
- `MAIL_USERNAME` (your SMTP username/email)
- `MAIL_PASSWORD` (your SMTP password/app password)
- `MAIL_USE_TLS` (`true` or `false`)
- `MAIL_USE_SSL` (`true` or `false`)
- `MAIL_FROM` (sender email shown in OTP mail)

## Notes

- BCCI profile link is stored per player and shown in dashboards.
- Initial sample users, players, and historical match records are auto-seeded on first run.
- Database file is created as `cric_ai.db` in project root.
