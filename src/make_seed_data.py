"""Generates a SYNTHETIC corpus (data/notices_seed.csv) - v2: ~500 notices, many phrasings, deliberate hard cases.
>>> It is NOT real data. It exists so the pipeline/demo works. For the final report, replace it with notices you
>>> collected yourself (same columns) and re-run train + evaluate scripts. State clearly in the report which data you used. <<<
Columns: id,source,url,text,category,dates,action,audience,ambiguous
  dates = ISO dates joined by '|' (reference annotation of EVERY explicit date), ambiguous = 1 if timing is vague/missing.
Run:  python -m src.make_seed_data"""
import csv, random, datetime as dt, os, string

random.seed(2026)
PROGS = ["BS AI", "BS CS", "BS SE", "BBA", "BS IT", "MS CS", "BS DS", "MBA", "BS EE"]
SUBJ = ["Natural Language Processing", "Data Structures", "Machine Learning", "Database Systems", "Operating Systems",
        "Calculus", "Linear Algebra", "Computer Networks", "Software Engineering", "Artificial Intelligence", "Statistics",
        "Discrete Structures", "Computer Vision", "Information Security", "Technical Writing", "Probability Theory"]
ROOMS = ["Room 12", "Lab 3", "Room B-204", "the Main Auditorium", "Room 305", "Seminar Hall", "Lab 7", "Room C-110", "the Examination Hall"]
TIMES = ["9:00 AM", "10:30 AM", "11:00 AM", "1:30 PM", "2:00 PM", "03:00 PM", "14:00", "8:30 AM", "4:00 PM", "12:15 PM"]
DOWS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
VAGUE = ["next week", "tomorrow", "soon", "later this month", "shortly", "in the coming days", "at the end of the month", "this Friday"]
START, SPAN = dt.date(2026, 12, 10), 200   # dates fall Dec 2026 - Jun 2027 so the "upcoming dates" tab has content


def aud():
    p, n, s, y = random.choice(PROGS), random.randint(1, 8), random.choice("ABC"), random.choice([2022, 2023, 2024, 2025])
    return random.choice([f"all {p} students", f"{p} students of Semester {n}", f"students of {p} (Section {s})",
                          f"all students of batch {y}", "all students", "final year students", f"{p} Semester {n} students",
                          f"all {p} students", f"{p} students of the {n}th semester", "all undergraduate students",
                          f"{p} students of batch {y}", "all MS CS scholars", "faculty members and students", "all registered students"])


def fmt_date(d, allow_noyear=True):
    M = d.strftime("%B")
    forms = [(f"{d.day} {M} {d.year}", 4), (f"{M} {d.day}, {d.year}", 3), (f"{d.day}th {M[:3]} {d.year}", 1),
             (f"{d.day:02d}/{d.month:02d}/{d.year}", 2), (d.isoformat(), 1), (f"{d.strftime('%A')}, {d.day} {M} {d.year}", 2),
             (f"{d.day} {M[:3]}, {d.year}", 1)]
    s = random.choices([f for f, _ in forms], [w for _, w in forms])[0]
    if allow_noyear and random.random() < 0.07 and M in s and str(d.year) in s:   # year omitted -> extractor must flag it
        s = f"{d.day} {M}"
    return s


def rdate(after=None, lo=2, hi=25):
    d = START + dt.timedelta(days=random.randint(0, SPAN)) if after is None else after + dt.timedelta(days=random.randint(lo, hi))
    return d, fmt_date(d)


def rrange():
    d = START + dt.timedelta(days=random.randint(0, SPAN)); d = d.replace(day=random.randint(1, 18))
    e = d.replace(day=d.day + random.randint(3, 9)); M = d.strftime("%B")
    return d, e, random.choice([f"{d.day}-{e.day} {M} {d.year}", f"{d.day} to {e.day} {M} {d.year}", f"{d.day}th - {e.day}th {M[:3]} {d.year}"])


EXAM = ["mid-term", "final-term", "supplementary", "sessional", "make-up", "improvement"]
CAT = {
 "Exams": dict(
  acts=["collect their roll number slips from the examination cell", "bring their university ID cards to the examination hall",
        "report to the examination hall 15 minutes before the paper", "submit the exam form to the controller office",
        "apply for re-checking of papers through the portal", "download the admit card from the student portal",
        "verify their exam schedule on the portal", "bring a valid CNIC along with the admit card"],
  tmpl=["Notice: The {exam} examinations for {aud} will commence from {d1}. The date sheet is attached. Students must {act} by {d2}.",
        "It is hereby notified that the {exam} paper of {subj} for {aud} will be held on {d1} at {time} in {room}. Students are required to {act}.",
        "Datesheet of {exam} Examinations: {aud} are informed that the exams start on {d1}. {Act}. Candidates without admit cards will not be allowed to appear in the paper.",
        "The {exam} examination schedule has been uploaded. The {subj} paper will be conducted on {d1}. {Aud} should {act} before {d2}.",
        "{Aud} are informed that {exam} exams will be held from {dr} in {room}. Please {act}.",
        "The {subj} {exam} paper has been rescheduled to {d1} at {time}. {Aud} are advised to {act}.",
        "Examination Branch: Result of the {exam} term for {aud} has been declared. Students who wish to challenge a grade must {act} on or before {d1}.",
        "Seating plan for the {exam} examination of {subj} will be displayed outside {room} on {d1}. {Aud} must {act}.",
        "Exam form submission for {aud} is open. The form must be filled online and students should {act} by {d1}. Forms submitted after {d2} will carry a fine.",
        "The {subj} quiz for {aud} will be conducted on {d1} during the lecture hour. Students are to report on time; use of mobile phones is strictly prohibited.",
        "Re-sit of the {exam} examination for {aud} is scheduled on {d1}. It is mandatory for students to {act}."]),
 "Assignments/Projects": dict(
  acts=["submit the assignment on the LMS", "upload the project report in PDF format", "submit the group proposal to the course instructor",
        "email the completed lab report to the teaching assistant", "present their project proposal in class",
        "submit a hard copy of the report to the department office", "upload the source code to the course repository",
        "form groups and send the names to the instructor"],
  tmpl=["Assignment {n} of {subj} is assigned to {aud}. Students must {act} on or before {d1}. Late submissions will not be accepted.",
        "{Aud} are directed to {act} by {d1}. The project carries {w} marks. Plagiarism will result in zero marks.",
        "Project proposal for {subj}: groups of {g} students should {act} before {d1}. Proposal presentations will take place on {d2}.",
        "The {subj} term project guidelines are available. {Aud} must {act} by {d1}. Late submissions will lose marks.",
        "Deadline extended: the {subj} assignment deadline for {aud} has been extended to {d1}. Please {act}.",
        "Lab Task {n} ({subj}) has been posted on the LMS. {Aud} should {act} within one week; the final submission date is {d1}.",
        "Final project demonstrations of {subj} will be held from {dr} for {aud}. Groups are required to {act} before the demo.",
        "{Aud}: viva voce for the {subj} project is scheduled on {d1} at {time} in {room}. Each group must {act}.",
        "Reminder - the {subj} assignment is due {d1}. Submissions through email will not be accepted, so students need to {act}.",
        "Case study report of {subj} is due on {d1}. The report carries {w} marks and students should {act}."]),
 "Fees": dict(
  acts=["pay the semester fee at any designated bank branch", "submit the paid challan copy to the accounts office",
        "apply for fee installments through the student portal", "clear all outstanding dues", "collect the fee challan from the accounts office",
        "submit the fee concession form with supporting documents", "upload the paid challan on the portal"],
  tmpl=["The fee challan for the {term} semester has been issued for {aud}. Students are required to {act} by {d1}. A late fee of Rs. {amt} per day will be charged after the due date.",
        "Last date for fee submission without fine is {d1}. {Aud} should {act}. Installment requests will be entertained until {d2}.",
        "Fee payment reminder: {aud} must {act} before {d1}. A fine of Rs. {amt} applies thereafter, and defaulters will not be allowed to sit in the examination.",
        "Accounts Office: {aud} who have not paid dues are requested to {act}. Names of defaulters will be displayed on {d1}.",
        "Fee refund requests for {aud} will be accepted until {d1}. Students must {act} and attach a copy of the challan.",
        "Notice regarding revised fee structure: the tuition fee for the {term} semester is Rs. {amt2}. {Aud} should {act} by {d1}.",
        "Scholarship holders among {aud} are exempt from the late fee, but must still {act} before {d1}.",
        "Fee installment plan: first installment of Rs. {amt2} is due on {d1} and the second on {d2}. {Aud} are advised to {act}.",
        "Charges of Rs. {amt} will be levied on challans paid after {d1}. Please {act} to avoid a fine."]),
 "Classes/Timetable": dict(
  acts=["check the updated timetable on the portal", "attend the rescheduled lecture in {room}", "report to the department office for section allocation",
        "download the revised timetable from the website", "contact their class representative for details", "attend the make-up class in {room}"],
  tmpl=["The timetable for {aud} has been revised. Classes of {subj} will now be held on {dow} in {room} from {time}. Students should {act}.",
        "Due to {reason}, the {subj} class scheduled on {d1} is rescheduled to {d2} at {time}. {Aud} are advised to {act}.",
        "Fall semester classes will begin on {d1} for {aud}. Students should {act}.",
        "The {subj} lecture of {dow} will be held in {room} instead. {Aud} are requested to {act}.",
        "Classes of {aud} will remain suspended on {d1} due to {reason}. A make-up class for {subj} will be held on {d2} at {time}.",
        "Spring semester registration closes on {d1}. {Aud} must {act} and confirm their course selection.",
        "Section change requests for {aud} will be accepted from {dr}. Students should {act}.",
        "Today's {subj} class stands cancelled because the instructor is on leave. {Aud} should {act}.",
        "Revised timetable: {subj} moves to {dow} {time} ({room}) effective {d1}. All other courses of {aud} remain unchanged.",
        "Winter break: classes for {aud} will resume on {d1}. Students are requested to {act}."]),
 "Events": dict(
  acts=["register through the Google form", "attend the session", "submit their team names to the society president",
        "participate in the competition", "bring their student ID cards", "sign up at the society desk"],
  tmpl=["The School of Artificial Intelligence is organizing a {event} on {d1} at {time} in {room}. {Aud} are invited to {act}.",
        "Registration for the {event} is open until {d1}. Interested students should {act}. Certificates will be awarded to all participants.",
        "{Aud} are informed that a {event} will be held on {d1}. Students are encouraged to {act}. Refreshments will be served.",
        "The Computing Society invites {aud} to a {event} from {dr}. Seats are limited, so please {act}.",
        "Join us for the {event}! Date: {d1}. Venue: {room}. Time: {time}. {Aud} may {act}.",
        "Call for participation: {event} on {d1}. Teams of {g} members can {act} before {d2}. Prizes worth Rs. {amt2} will be given.",
        "Bahria University will host a {event} on {d1}. Open to {aud}. Attendance is free; students are encouraged to {act}.",
        "Industry session: representatives from leading companies will visit for a {event} on {d1} at {time}. {Aud} must {act}.",
        "Annual Sports Week for {aud} will be held from {dr}. Students interested in the trials should {act}."]),
 "General/Administration": dict(
  acts=["update their contact information in the student portal", "collect their degree certificates from the registrar office",
        "submit the scholarship application form", "return all library books", "renew their transport cards",
        "complete the course evaluation survey", "collect their ID cards from the security office", "submit the clearance form"],
  tmpl=["All {aud} are informed that the {dept} office will remain closed on {d1} on account of {holiday}. Regular operations will resume on {d2}.",
        "{Aud} are requested to {act}. This is a mandatory requirement for all students.",
        "Applications for the merit scholarship are invited from {aud}. The last date to apply is {d1}. Students should {act}.",
        "{Aud} are advised to {act}. The detailed schedule will be announced soon.",
        "Notice regarding the university {dept} services: {aud} should {act} by {d1}.",
        "The university will observe a holiday on {d1} on account of {holiday}. {Aud} are informed accordingly.",
        "Degree attestation and transcript requests of {aud} will be processed from {dr}. Applicants should {act}.",
        "Convocation notice: graduating students among {aud} must {act} by {d1}. The convocation will be held on {d2}.",
        "The {dept} will carry out maintenance on {d1}; services will be unavailable. {Aud} are requested to plan accordingly.",
        "Library timings for {aud} are changed to {time} onwards during the break. Students are requested to {act} before {d1}.",
        "Parking permits for the new session are being issued. {Aud} are required to {act} latest by {d1}."]),
}
NOISE = ["For further queries, please contact the concerned department.", "Students must check the portal regularly for updates.",
         "This notice is issued with the approval of the competent authority.", "Please check the LMS regularly.",
         "No request will be entertained after the due date.", "The notice is also available on the university website.",
         "Any change will be communicated through official channels.", "The undersigned can be reached at the main office.",
         "Students are advised to read the notice carefully."]
CROSS = ["Quiz 2 will be announced separately.", "The fee challan can be downloaded from the portal.",
         "Seminar attendance will be marked by the society.", "Assignment deadlines remain unchanged.",
         "Timetable updates will follow.", "Exam seating plans will be displayed on the notice board.",
         "Students with pending dues should visit the accounts office.", "Classes will continue as per the regular schedule.",
         "Registration for the upcoming workshop is also open.", "The project submission portal will remain open until the deadline."]
HEAD = ["", "NOTICE\n", "Notice No. {n}/2026\n", "Office of the Registrar\n", "School of Artificial Intelligence\n",
        "Office of the Controller of Examinations\n", "OFFICIAL NOTICE\n", "Ref: BU/{n}/2026\n", "Dean's Office - Notice\n", "URGENT\n"]
SIGN = ["", "", "", "\nRegistrar", "\n- Controller of Examinations", "\nHead of Department", "\nDirector Academics", "\nAccounts Officer"]
COUNTS = {"Exams": 90, "Assignments/Projects": 80, "Fees": 75, "Classes/Timetable": 90, "Events": 80, "General/Administration": 85}


def fields(t):
    return {f for _, f, _, _ in string.Formatter().parse(t) if f}


rows = []
for cat, n in COUNTS.items():
    spec = CAT[cat]
    for _ in range(n):
        t = random.choice(spec["tmpl"]); need = fields(t)
        ref, ambiguous, slots = [], 0, {}
        d1, s1 = rdate(); d2, s2 = rdate(after=d1)
        slots.update(d1=s1, d2=s2)
        if "dr" in need:
            a_, b_, slots["dr"] = rrange(); ref += [a_.isoformat(), b_.isoformat()]
        if "d1" in need:
            if random.random() < 0.10: slots["d1"] = random.choice(VAGUE); ambiguous = 1
            else: ref.append(d1.isoformat())
        if "d2" in need: ref.append(d2.isoformat())
        act = random.choice(spec["acts"]).format(room=random.choice(ROOMS))
        a = aud()
        slots.update(exam=random.choice(EXAM), subj=random.choice(SUBJ), room=random.choice(ROOMS), time=random.choice(TIMES),
                     dow=random.choice(DOWS), n=random.randint(1, 4), w=random.choice([5, 10, 15, 20]), g=random.randint(2, 4),
                     term=random.choice(["Fall", "Spring", "Summer"]), amt=random.choice([200, 500, 1000, 2000]),
                     amt2=random.choice(["25,000", "45,000", "60,000", "75,000"]),
                     reason=random.choice(["faculty unavailability", "a public holiday", "maintenance work", "a university event", "inclement weather"]),
                     event=random.choice(["seminar on Generative AI", "career fair", "hackathon", "guest lecture by industry experts", "sports gala",
                                          "workshop on Data Science", "debate competition", "open house", "alumni meetup", "robotics showcase"]),
                     dept=random.choice(["accounts", "admissions", "library", "transport", "registrar", "IT"]),
                     holiday=random.choice(["Eid-ul-Fitr", "Pakistan Day", "a public holiday", "Ashura", "Labour Day", "Eid-ul-Adha"]),
                     act=act, Act=act[0].upper() + act[1:], aud=a, Aud=a[0].upper() + a[1:])
        text = t.format(**slots)
        if random.random() < 0.55: text += " " + random.choice(NOISE)
        if random.random() < 0.22: text += " " + random.choice(CROSS)
        if random.random() < 0.06:   # notice that also promises later, vague timing
            text += " The revised dates will be announced soon."; ambiguous = 1
        h = random.choice(HEAD).format(n=random.randint(10, 400))
        if random.random() < 0.30:     # issue-date line: counts as an explicit date in the annotation
            di, si = rdate(); h += f"Dated: {si}\n"; ref.insert(0, di.isoformat())
        text = (h + text).strip() + random.choice(SIGN)
        rows.append(dict(id=0, source="SYNTHETIC", url="", text=text, category=cat, dates="|".join(dict.fromkeys(ref)),
                         action=act if ("act" in need or "Act" in need) else "",
                         audience=a if ("aud" in need or "Aud" in need) else "students", ambiguous=ambiguous))
random.shuffle(rows)
for k, r in enumerate(rows, 1): r["id"] = k
os.makedirs("data", exist_ok=True)
with open("data/notices_seed.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", len(rows), "synthetic notices")
