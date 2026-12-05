"""Reference (golden) replies for the executable questions of the ktp_hard suite.

Used only by tools/validate_suites.py to prove that the hidden tests and the
expected SQL rows are correct. Models never see these.
"""

PYTHON = {
    "code_uprn": '''
def is_valid_uprn(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        s = str(value)
    elif isinstance(value, str):
        s = value.strip()
    else:
        return False
    if not s.isdigit() or not (1 <= len(s) <= 12):
        return False
    return int(s) > 0
''',
    "code_vsc": '''
def vsc_noticeable(before, after):
    return after < 27 and after < 0.8 * before
''',
    "code_party_wall_date": '''
import calendar
from datetime import date

def earliest_start(served, notice_type):
    months = {"s1": 1, "s6": 1, "s3": 2}
    if notice_type not in months:
        raise ValueError(notice_type)
    m = served.month - 1 + months[notice_type]
    y = served.year + m // 12
    m = m % 12 + 1
    d = min(served.day, calendar.monthrange(y, m)[1])
    return date(y, m, d)
''',
    "code_variants": '''
from collections import Counter

def trace_variants(events):
    traces = {}
    for case, act in events:
        traces.setdefault(case, []).append(act)
    return dict(Counter(tuple(t) for t in traces.values()))
''',
    "code_dfg": '''
def directly_follows(events):
    last = {}
    out = {}
    for case, act in events:
        if case in last:
            key = (last[case], act)
            out[key] = out.get(key, 0) + 1
        last[case] = act
    return out
''',
    "code_shoelace": '''
def polygon_area(points):
    pts = list(points)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    s = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2
''',
    "code_waldram": '''
def adequately_lit(grid):
    cells = [v for row in grid for v in row if v is not None]
    if not cells:
        raise ValueError("empty room")
    return sum(1 for v in cells if v >= 0.2) / len(cells) >= 0.5
''',
    "code_planning_ref": '''
import re

def parse_planning_ref(ref):
    m = re.fullmatch(r"\\s*(\\d{2}|\\d{4})/(\\d{3,6})/([A-Za-z]{1,6})\\s*", ref)
    if not m:
        return None
    y = int(m.group(1))
    if len(m.group(1)) == 2:
        y += 2000
    return {"year": y, "number": int(m.group(2)), "type": m.group(3).upper()}
''',
    "code_haversine": '''
import math

def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(a))
''',
    "code_cross_sell": '''
def cross_sell(p):
    out = []
    if p["height_m"] >= 25 or p["storeys"] >= 8:
        out.append("Wind")
    exc = p["excavation_distance_m"]
    if (exc is not None and exc <= 3) or p["on_boundary"]:
        out.append("Party Wall")
    if p["windows_face_site"] and p["massing_increase"]:
        out.append("Rights of Light")
    rw, rl = p["runway_distance_m"], p["railway_distance_m"]
    if p["glazed_facade"] and ((rw is not None and rw <= 1000) or (rl is not None and rl <= 500)):
        out.append("Solar Glare")
    if not p["has_context_model"] and not p["has_survey"]:
        out.append("Measured Survey")
    if p["mentions_carbon"]:
        out.append("Solar PV")
    return sorted(out)
''',
    "code_working_days": '''
from datetime import timedelta

def working_days(start, end, holidays=()):
    hol = set(holidays)
    n = 0
    d = start
    while d < end:
        d += timedelta(days=1)
        if d.weekday() < 5 and d not in hol:
            n += 1
    return n
''',
    "code_sunlight": '''
def sunlight_fails(bearing, annual_before, annual_after, winter_before, winter_after):
    return (90 <= bearing <= 270
            and (annual_after < 25 or winter_after < 5)
            and (annual_after < 0.8 * annual_before or winter_after < 0.8 * winter_before)
            and (annual_before - annual_after) > 4)
''',
}

SQL = {
    "sql_top_clients": """
SELECT c.name, SUM(p.fee) AS total
FROM clients c JOIN projects p ON p.client_id = c.client_id
GROUP BY c.client_id ORDER BY total DESC LIMIT 3
""",
    "sql_fastest_payers": """
SELECT c.name, ROUND(AVG(julianday(i.paid_date) - julianday(i.issued_date)), 1) AS days
FROM clients c JOIN projects p ON p.client_id = c.client_id
JOIN invoices i ON i.project_id = p.project_id
WHERE i.paid_date IS NOT NULL
GROUP BY c.client_id ORDER BY days ASC
""",
    "sql_lapsed_clients": """
SELECT name FROM clients
WHERE client_id IN (SELECT client_id FROM projects WHERE start_date < '2025-01-01')
  AND client_id NOT IN (SELECT client_id FROM projects WHERE start_date LIKE '2025-%')
""",
    "sql_cross_sell_targets": """
SELECT c.name, MIN(p.service)
FROM clients c JOIN projects p ON p.client_id = c.client_id
GROUP BY c.client_id HAVING COUNT(DISTINCT p.service) = 1
""",
    "sql_outstanding": """
SELECT c.name, SUM(i.amount)
FROM clients c JOIN projects p ON p.client_id = c.client_id
JOIN invoices i ON i.project_id = p.project_id
WHERE i.paid_date IS NULL GROUP BY c.client_id
""",
    "sql_revenue_by_year": """
SELECT strftime('%Y', issued_date) AS yr, SUM(amount)
FROM invoices WHERE paid_date IS NOT NULL GROUP BY yr ORDER BY yr
""",
    "sql_services_clients": """
SELECT service, COUNT(DISTINCT client_id) AS n FROM projects
GROUP BY service HAVING n >= 2 ORDER BY n DESC, service ASC
""",
    "sql_developer_share": """
SELECT ROUND(100.0 * SUM(CASE WHEN c.sector = 'Developer' THEN p.fee ELSE 0 END) / SUM(p.fee), 1)
FROM projects p JOIN clients c ON c.client_id = p.client_id
""",
}
