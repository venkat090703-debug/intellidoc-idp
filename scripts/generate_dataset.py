"""Generate a labelled synthetic document dataset.

Why synthetic? The Kaggle / RVL-CDIP datasets named in the brief either
need a Kaggle login, are tens of GB (RVL-CDIP) or carry no field-level
labels. Generating documents gives us *exact* ground truth for every
field, entity span and text line, which we need to fine-tune the NER
model and to measure accuracy. All people, companies and ID numbers are
fake (Faker) and every ID card is printed as a SPECIMEN.

Outputs (under ``data/synthetic``)::

    train.jsonl      text + entity spans + fields (no images) - training
    eval/            rendered PNG / scanned JPG / digital PDF files
    eval/labels.jsonl ground truth for each rendered file
    ../samples/      one demo file per document type (committed to git)

Usage::

    python -m scripts.generate_dataset --train 1350 --eval 54
"""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from faker import Faker
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idp.extraction.patterns import verhoeff_check_digit  # noqa: E402

OUT_DIR = ROOT / "data" / "synthetic"
SAMPLES_DIR = ROOT / "data" / "samples"
PAGE_W, PAGE_H = 1240, 1754  # A4 at 150 dpi
DOC_TYPES = ["invoice", "id_card", "resume", "insurance_claim",
             "medical_record", "shipping_document", "application_form",
             "report", "utility_bill"]

fake = Faker("en_IN")


# --------------------------------------------------------------- fonts ---
def _font_file(bold: bool) -> str | None:
    """Find a TrueType font on Windows, Linux or macOS."""
    names = (["arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"]
             if bold else ["arial.ttf", "DejaVuSans.ttf", "Arial.ttf"])
    folders = [Path("C:/Windows/Fonts"),
               Path("/usr/share/fonts/truetype/dejavu"),
               Path("/usr/share/fonts/TTF"), Path("/Library/Fonts"),
               Path("/System/Library/Fonts/Supplemental")]
    for folder in folders:
        for name in names:
            if (folder / name).exists():
                return str(folder / name)
    return None


_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False):
    """Return a cached font, falling back to Pillow's built-in one."""
    key = (size, bold)
    if key not in _FONT_CACHE:
        path = _font_file(bold)
        _FONT_CACHE[key] = (ImageFont.truetype(path, size) if path
                            else ImageFont.load_default(size))
    return _FONT_CACHE[key]


# ------------------------------------------------------- document model ---
Segment = str | tuple[str, str]  # plain text or (text, NER label)


@dataclass
class Line:
    """One rendered line: cells at x positions, each cell = segments."""

    cells: list[tuple[int, list[Segment]]]
    size: int = 24
    bold: bool = False
    space_after: int = 14


@dataclass
class SyntheticDoc:
    """A document under construction plus its ground truth."""

    doc_type: str
    width: int = PAGE_W
    height: int = PAGE_H
    lines: list[Line] = field(default_factory=list)
    fields: dict = field(default_factory=dict)

    def add(self, *segments: Segment, x: int = 90, size: int = 24,
            bold: bool = False, space: int = 14) -> None:
        """Add a single-cell line."""
        self.lines.append(Line([(x, list(segments))], size, bold, space))

    def row(self, cells: list[tuple[int, list[Segment]]], size: int = 24,
            bold: bool = False, space: int = 14) -> None:
        """Add a multi-column line (table row / two fields side by side)."""
        self.lines.append(Line(cells, size, bold, space))

    def gap(self, pixels: int = 20) -> None:
        """Extra vertical space after the previous line."""
        if self.lines:
            self.lines[-1].space_after += pixels

    # ---- text + entity spans -------------------------------------------
    def text_and_entities(self) -> tuple[str, list[list]]:
        """Plain text (cells joined by two spaces) and entity offsets."""
        parts: list[str] = []
        entities: list[list] = []
        cursor = 0
        for line_index, line in enumerate(self.lines):
            if line_index:
                parts.append("\n")
                cursor += 1
            for cell_index, (_, segments) in enumerate(line.cells):
                if cell_index:
                    parts.append("  ")
                    cursor += 2
                for seg in segments:
                    text, label = (seg, None) if isinstance(seg, str) else seg
                    if label:
                        entities.append([cursor, cursor + len(text), label])
                    parts.append(text)
                    cursor += len(text)
        return "".join(parts), entities

    # ---- rendering -------------------------------------------------------
    def render(self) -> tuple[Image.Image, list[dict]]:
        """Draw the document; returns the image and line boxes."""
        image = Image.new("RGB", (self.width, self.height), "white")
        draw = ImageDraw.Draw(image)
        y = 70 if self.width == PAGE_W else 40
        boxes = []
        for line in self.lines:
            fnt = font(line.size, line.bold)
            line_box = None
            texts = []
            for x, segments in line.cells:
                cell_text = "".join(s if isinstance(s, str) else s[0]
                                    for s in segments)
                draw.text((x, y), cell_text, fill=(20, 20, 20), font=fnt)
                box = draw.textbbox((x, y), cell_text, font=fnt)
                line_box = box if line_box is None else (
                    min(line_box[0], box[0]), min(line_box[1], box[1]),
                    max(line_box[2], box[2]), max(line_box[3], box[3]))
                texts.append(cell_text)
            boxes.append({"text": "  ".join(texts), "bbox": list(line_box)})
            y += line.size + line.space_after
        if self.width == PAGE_W:  # crop unused paper at the bottom
            image = image.crop((0, 0, self.width, min(self.height, y + 80)))
        return image, boxes

    def render_pdf(self) -> bytes:
        """Write a *digital* PDF (real text layer) of the document."""
        import pymupdf as fitz

        scale = 595 / PAGE_W  # A4 width in points / pixels
        height = (sum(ln.size + ln.space_after for ln in self.lines) + 150)
        pdf = fitz.open()
        page = pdf.new_page(width=self.width * scale,
                            height=max(400, height * scale))
        y = 70
        for line in self.lines:
            for x, segments in line.cells:
                text = "".join(s if isinstance(s, str) else s[0]
                               for s in segments)
                page.insert_text(
                    (x * scale, (y + line.size * 0.85) * scale), text,
                    fontsize=line.size * scale * 0.95,
                    fontname="hebo" if line.bold else "helv")
            y += line.size + line.space_after
        data = pdf.tobytes()
        pdf.close()
        return data


# ------------------------------------------------------- value helpers ---
DATE_FORMATS = ["%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%B %d, %Y", "%Y-%m-%d"]


def rand_date(start_year: int = 2023, end_year: int = 2026) -> date:
    """Random date between Jan ``start_year`` and Dec ``end_year``."""
    start = date(start_year, 1, 1)
    days = (date(end_year, 12, 1) - start).days
    return start + timedelta(days=random.randint(0, days))


def fmt_date(value: date) -> str:
    """Format a date in one of the common Indian/ISO styles."""
    return value.strftime(random.choice(DATE_FORMATS))


def money(value: float) -> str:
    """Indian or western digit grouping, always two decimals."""
    if random.random() < 0.5:
        return f"{value:,.2f}"
    whole, dec = f"{value:.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail]) + "." + dec if groups else \
        f"{tail}.{dec}"


def short_address() -> str:
    """A fake one-line postal address with PIN code."""
    return (f"{fake.building_number()}, {fake.street_name()}, "
            f"{fake.city()} - {fake.postcode()}")


def company() -> str:
    """A fake company name with a legal suffix."""
    suffix = random.choice(["Pvt Ltd", "Ltd", "Enterprises", "Solutions",
                            "Traders", "Industries", "Technologies LLP"])
    middle = random.choice(["Global", "Prime", "Sun", "Metro", "Apex",
                            "Nova", "Indus", "Blue"])
    return f"{fake.last_name()} {middle} {suffix}"


def person() -> str:
    """A fake Indian person name (first + last)."""
    return f"{fake.first_name()} {fake.last_name()}"


def gstin() -> str:
    """A GSTIN with the correct 15-character structure."""
    letters = "".join(random.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=5))
    return (f"{random.randint(1, 37):02d}{letters}{random.randint(1000, 9999)}"
            f"{random.choice('ABCDEFGHJK')}{random.randint(1, 9)}Z"
            f"{random.choice('0123456789ABCDEFGHIJ')}")


def pan() -> str:
    """A PAN with the correct ``AAAAA9999A`` structure."""
    letters = "".join(random.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3))
    return (f"{letters}P{random.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}"
            f"{random.randint(1000, 9999)}"
            f"{random.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}")


def aadhaar() -> str:
    """A 12-digit Aadhaar number with a valid Verhoeff digit."""
    body = str(random.randint(2, 9)) + "".join(
        random.choices("0123456789", k=10))
    digits = body + verhoeff_check_digit(body)
    return f"{digits[:4]} {digits[4:8]} {digits[8:]}"


def passport() -> str:
    """An Indian passport number (letter + 7 digits)."""
    return random.choice("ABCDEFGHJKLMNPRSTUVW") + str(
        random.randint(1, 9)) + f"{random.randint(0, 999999):06d}"


def phone() -> str:
    """An Indian mobile number in one of several layouts."""
    number = f"{random.randint(6, 9)}{random.randint(0, 999999999):09d}"
    return random.choice([f"+91 {number[:5]} {number[5:]}",
                          f"{number[:5]} {number[5:]}", f"+91-{number}"])


# ------------------------------------------------------- templates -------
def make_invoice() -> SyntheticDoc:
    """An invoice with GSTIN, line items, tax and totals."""
    doc = SyntheticDoc("invoice")
    vendor, customer = company(), company()
    inv_no = random.choice(["INV", "TI", "BILL"]) + \
        f"-{random.randint(2023, 2026)}-{random.randint(100, 99999):05d}"
    inv_date = rand_date()
    due = inv_date + timedelta(days=random.choice([7, 15, 30, 45]))
    tax_id = gstin()
    doc.add(random.choice(["TAX INVOICE", "INVOICE"]), size=40, bold=True,
            space=24)
    doc.add((vendor, "ORG"), size=30, bold=True)
    doc.add((short_address(), "ADDRESS"))
    doc.add("GSTIN: ", (tax_id, "ID"), space=30)
    doc.row([(90, ["Invoice No: ", (inv_no, "ID")]),
             (700, ["Invoice Date: ", (fmt_date(inv_date), "DATE")])])
    doc.row([(700, ["Due Date: ", (fmt_date(due), "DATE")])], space=30)
    doc.add("Bill To:", bold=True)
    doc.add((customer, "ORG"))
    doc.add((short_address(), "ADDRESS"), space=40)
    cols = [90, 150, 700, 820, 1010]
    doc.row([(cols[0], ["#"]), (cols[1], ["Description"]),
             (cols[2], ["Qty"]), (cols[3], ["Unit Price"]),
             (cols[4], ["Amount"])], bold=True, space=20)
    products = ["Laptop Stand", "Wireless Mouse", "Office Chair",
                "LED Monitor 24in", "Printer Paper A4", "USB-C Hub",
                "Annual Support Plan", "Cloud Hosting", "Desk Lamp",
                "Network Switch", "Consulting Hours", "Software License"]
    items, subtotal = [], 0.0
    for index, name in enumerate(random.sample(products,
                                                random.randint(2, 5)), 1):
        qty = random.randint(1, 12)
        price = round(random.uniform(150, 25000), 2)
        amount = round(qty * price, 2)
        subtotal += amount
        items.append({"description": name, "quantity": float(qty),
                      "unit_price": price, "amount": amount})
        doc.row([(cols[0], [str(index)]), (cols[1], [name]),
                 (cols[2], [str(qty)]), (cols[3], [money(price)]),
                 (cols[4], [money(amount)])])
    subtotal = round(subtotal, 2)
    rate = random.choice([5, 12, 18])
    tax = round(subtotal * rate / 100, 2)
    total = round(subtotal + tax, 2)
    cur = random.choice(["Rs. ", "INR "])
    doc.gap(30)
    doc.row([(700, ["Subtotal: ", (cur + money(subtotal), "AMOUNT")])])
    doc.row([(700, [f"GST ({rate}%): ", (cur + money(tax), "AMOUNT")])])
    doc.row([(700, ["Total Amount: ", (cur + money(total), "AMOUNT")])],
            bold=True, space=60)
    doc.add("Thank you for your business!", size=22)
    doc.fields = {"invoice_number": inv_no,
                  "invoice_date": inv_date.isoformat(),
                  "due_date": due.isoformat(), "vendor_name": vendor,
                  "vendor_gstin": tax_id, "customer_name": customer,
                  "subtotal": subtotal, "tax_amount": tax,
                  "total_amount": total, "currency": "INR",
                  "line_items": items}
    return doc


def make_id_card() -> SyntheticDoc:
    """A SPECIMEN ID card (Aadhaar, PAN or passport style)."""
    doc = SyntheticDoc("id_card", width=1000, height=640)
    id_type = random.choice(["PAN", "Aadhaar", "Passport"])
    name, father = person(), person()
    dob = date(random.randint(1955, 2005), random.randint(1, 12),
               random.randint(1, 28))
    gender = random.choice(["Male", "Female"])
    number = {"PAN": pan, "Aadhaar": aadhaar, "Passport": passport}[id_type]()
    address = short_address()
    doc.add("IDENTITY CARD - SPECIMEN", x=60, size=34, bold=True, space=26)
    doc.add("ID Type: ", id_type, x=60, size=26)
    doc.add("Name: ", (name, "PERSON"), x=60, size=26)
    if id_type != "Aadhaar":
        doc.add("Father's Name: ", (father, "PERSON"), x=60, size=26)
    doc.add("Date of Birth: ", (fmt_date(dob), "DATE"), x=60, size=26)
    doc.add("Gender: ", gender, x=60, size=26)
    doc.add("ID Number: ", (number, "ID"), x=60, size=30, bold=True)
    if id_type != "PAN":
        doc.add("Address: ", (address, "ADDRESS"), x=60, size=22)
    doc.add("SYNTHETIC DATA - NOT A VALID DOCUMENT", x=60, size=18)
    doc.fields = {"id_type": id_type, "id_number": number.replace(" ", ""),
                  "name": name, "date_of_birth": dob.isoformat(),
                  "gender": gender}
    if id_type != "Aadhaar":
        doc.fields["father_name"] = father
    if id_type != "PAN":
        doc.fields["address"] = address
    return doc


SKILL_POOL = ["Python", "SQL", "Machine Learning", "Deep Learning", "NLP",
              "Computer Vision", "TensorFlow", "PyTorch", "Pandas", "NumPy",
              "Power BI", "Tableau", "Excel", "AWS", "Docker", "Git",
              "FastAPI", "Flask", "Django", "React", "Java", "JavaScript",
              "Kubernetes", "Spark", "Statistics", "Agile", "Linux"]
ROLES = ["Data Scientist", "Software Engineer", "ML Engineer",
         "Data Analyst", "Backend Developer", "Business Analyst"]
DEGREE_POOL = ["B.Tech in Computer Science", "B.E. in Electronics",
               "M.Sc in Data Science", "MBA in Finance", "BCA",
               "MCA", "B.Sc in Mathematics", "M.Tech in AI"]


def make_resume() -> SyntheticDoc:
    """A one-page resume with contact, skills, jobs and degree."""
    doc = SyntheticDoc("resume")
    name = person()
    email = (f"{name.split()[0].lower()}.{name.split()[1].lower()}"
             f"{random.randint(1, 99)}@"
             f"{random.choice(['gmail.com', 'outlook.com', 'yahoo.in'])}")
    tel = phone()
    location = f"{fake.city()}, {fake.state()}"
    years = random.randint(1, 15)
    role = random.choice(ROLES)
    skills = random.sample(SKILL_POOL, random.randint(5, 9))
    orgs = [company() for _ in range(random.randint(1, 3))]
    degree = random.choice(DEGREE_POOL)
    college = fake.city() + " " + random.choice(
        ["Institute of Technology", "University", "College of Engineering"])
    handle = name.lower().replace(" ", "-")
    doc.add((name, "PERSON"), size=40, bold=True, space=18)
    doc.add(f"{role}", size=26, space=14)
    doc.add(f"Email: {email}  |  Phone: {tel}")
    doc.add("Location: ", (location, "ADDRESS"))
    doc.add(f"linkedin.com/in/{handle}", space=30)
    doc.add("PROFESSIONAL SUMMARY", size=28, bold=True)
    doc.add(f"{role} with {years}+ years of experience building data "
            "driven products.")
    doc.add("Passionate about clean code, automation and teamwork.",
            space=30)
    doc.add("SKILLS", size=28, bold=True)
    doc.add(", ".join(skills[:5]))
    if len(skills) > 5:
        doc.add(", ".join(skills[5:]))
    doc.gap(16)
    doc.add("EXPERIENCE", size=28, bold=True)
    year = 2026
    for org in orgs:
        start = year - random.randint(1, 5)
        doc.add(f"{random.choice(ROLES)}, ", (org, "ORG"),
                f" ({start} - {'Present' if year == 2026 else year})")
        doc.add(f"- Delivered {random.randint(2, 9)} projects using "
                f"{random.choice(skills)} and {random.choice(skills)}.",
                x=120)
        year = start
    doc.gap(16)
    doc.add("EDUCATION", size=28, bold=True)
    doc.add(f"{degree}, ", (college, "ORG"),
            f" ({year - random.randint(0, 2)})")
    doc.fields = {"name": name, "email": email.lower(), "phone": tel,
                  "location": location, "experience_years": float(years),
                  "skills": skills,
                  "education": [f"{degree}, {college}"],
                  "organizations": orgs}
    return doc


DIAGNOSES = ["Acute Appendicitis", "Dengue Fever", "Type 2 Diabetes Mellitus",
             "Fracture of Left Radius", "Viral Pneumonia", "Hypertension",
             "Kidney Stones", "Typhoid Fever", "Migraine", "Asthma"]


def hospital() -> str:
    """A fake hospital name."""
    kind = random.choice(["Multispeciality", "Memorial", "City", "Care",
                          "General"])
    return (f"{fake.last_name()} {kind} "
            f"{random.choice(['Hospital', 'Clinic', 'Medical Centre'])}")


def make_insurance_claim() -> SyntheticDoc:
    """A health-insurance claim form."""
    doc = SyntheticDoc("insurance_claim")
    insurer = f"{fake.last_name()} General Insurance Co. Ltd"
    claim_no = f"CLM{random.randint(10**8, 10**9 - 1)}"
    policy_no = (f"POL/{random.randint(2020, 2026)}/"
                 f"{random.randint(10**5, 10**6 - 1)}")
    name, hosp = person(), hospital()
    admit = rand_date()
    discharge = admit + timedelta(days=random.randint(1, 12))
    diagnosis = random.choice(DIAGNOSES)
    amount = round(random.uniform(8000, 450000), 2)
    doc.add("HEALTH INSURANCE CLAIM FORM", size=36, bold=True, space=20)
    doc.add((insurer, "ORG"), size=26, space=30)
    doc.row([(90, ["Claim No: ", (claim_no, "ID")]),
             (680, ["Policy No: ", (policy_no, "ID")])], space=26)
    doc.add("Claimant Name: ", (name, "PERSON"))
    doc.add("Relationship to Insured: Self")
    doc.add("Hospital Name: ", (hosp, "ORG"))
    doc.add("Date of Admission: ", (fmt_date(admit), "DATE"))
    doc.add("Date of Discharge: ", (fmt_date(discharge), "DATE"))
    doc.add(f"Diagnosis: {diagnosis}")
    doc.add("Claim Amount: ", ("Rs. " + money(amount), "AMOUNT"), bold=True,
            space=40)
    doc.add("Declaration: I hereby declare that the information furnished")
    doc.add("in this claim form is true and correct.", space=40)
    doc.add("Signature of Claimant", size=22)
    doc.fields = {"claim_number": claim_no, "policy_number": policy_no,
                  "claimant_name": name, "hospital_name": hosp,
                  "admission_date": admit.isoformat(),
                  "discharge_date": discharge.isoformat(),
                  "diagnosis": diagnosis, "claim_amount": amount}
    return doc


def make_medical_record() -> SyntheticDoc:
    """A prescription / lab report with medicines and results."""
    doc = SyntheticDoc("medical_record")
    hosp, name, doctor = hospital(), person(), "Dr. " + person()
    uhid = f"UHID{random.randint(10**6, 10**7 - 1)}"
    age = random.randint(5, 85)
    gender = random.choice(["Male", "Female"])
    visit = rand_date()
    diagnosis = random.choice(DIAGNOSES)
    tests = random.sample(["Hemoglobin: 13.2 g/dL", "Blood Sugar (F): "
                           "126 mg/dL", "WBC Count: 9800 /uL",
                           "Platelets: 1.8 lakh/uL", "Creatinine: 1.1 "
                           "mg/dL", "Cholesterol: 210 mg/dL"], 3)
    meds = random.sample(["Tab. Paracetamol 650 mg - thrice daily",
                          "Tab. Metformin 500 mg - twice daily",
                          "Cap. Amoxicillin 500 mg - thrice daily",
                          "Tab. Amlodipine 5 mg - once daily",
                          "Syp. Cough Relief 10 ml - at night",
                          "Tab. Pantoprazole 40 mg - before breakfast"], 3)
    doc.add((hosp, "ORG"), size=34, bold=True, space=14)
    doc.add("OUTPATIENT MEDICAL RECORD", size=28, bold=True, space=30)
    doc.row([(90, ["Patient Name: ", (name, "PERSON")]),
             (720, ["Patient ID: ", (uhid, "ID")])])
    doc.row([(90, [f"Age: {age} years"]), (720, [f"Gender: {gender}"])])
    doc.add("Visit Date: ", (fmt_date(visit), "DATE"))
    doc.add("Consulting Doctor: ", (doctor, "PERSON"), space=26)
    doc.add(f"Diagnosis: {diagnosis}", bold=True, space=26)
    doc.add("Test Results:", bold=True)
    for test in tests:
        doc.add(f"- {test}", x=120)
    doc.gap(14)
    doc.add("Prescription:", bold=True)
    for med in meds:
        doc.add(f"- {med}", x=120)
    doc.gap(14)
    doc.add("Advice: Follow up after 2 weeks. Drink plenty of fluids.")
    doc.fields = {"patient_name": name, "patient_id": uhid,
                  "age": float(age), "gender": gender,
                  "visit_date": visit.isoformat(), "doctor_name": doctor,
                  "diagnosis": diagnosis, "test_results": tests,
                  "prescriptions": meds}
    return doc


PORTS = ["Chennai", "Nhava Sheva", "Mundra", "Kolkata", "Visakhapatnam",
         "Cochin", "Rotterdam", "Singapore", "Dubai", "Hamburg",
         "Los Angeles", "Colombo"]


def make_shipping_document() -> SyntheticDoc:
    """A bill of lading or delivery note."""
    doc = SyntheticDoc("shipping_document")
    kind = random.choice(["BILL OF LADING", "DELIVERY NOTE"])
    label = "B/L No" if kind == "BILL OF LADING" else "Delivery Note No"
    number = (random.choice(["MAEU", "BL", "DN", "ONEY"])
              + str(random.randint(10**7, 10**8 - 1)))
    ship_date = rand_date()
    shipper, consignee = company(), company()
    origin, dest = random.sample(PORTS, 2)
    weight = f"{random.randint(500, 25000):,} KG"
    value = round(random.uniform(5000, 250000), 2)
    doc.add(kind, size=38, bold=True, space=24)
    doc.row([(90, [f"{label}: ", (number, "ID")]),
             (720, ["Shipment Date: ", (fmt_date(ship_date), "DATE")])],
            space=26)
    doc.add("Shipper: ", (shipper, "ORG"))
    doc.add((short_address(), "ADDRESS"), space=20)
    doc.add("Consignee: ", (consignee, "ORG"))
    doc.add((short_address(), "ADDRESS"), space=26)
    doc.add(f"Port of Loading: {origin}")
    doc.add(f"Port of Discharge: {dest}")
    doc.add(f"Vessel: MV {fake.last_name().upper()} {random.randint(1, 9)}")
    doc.add(f"Container No: {random.choice(['MSKU', 'TGHU', 'CAIU'])}"
            f"{random.randint(10**6, 10**7 - 1)}", space=26)
    goods = random.choice(["Cotton Yarn", "Auto Parts", "Spices",
                           "Machinery Spares", "Ceramic Tiles"])
    doc.add(f"Description of Goods: {goods}")
    doc.add(f"Gross Weight: {weight}")
    doc.add("Invoice Value: ", ("USD " + f"{value:,.2f}", "AMOUNT"),
            bold=True)
    doc.fields = {"document_number": number,
                  "ship_date": ship_date.isoformat(), "shipper": shipper,
                  "consignee": consignee, "port_of_loading": origin,
                  "port_of_discharge": dest, "invoice_value": value,
                  "gross_weight": weight}
    return doc


SERVICES = ["Income Certificate", "Caste Certificate", "Birth Certificate",
            "Residence Certificate", "Old Age Pension Scheme",
            "Ration Card", "Trade License"]


def make_application_form() -> SyntheticDoc:
    """A government service application form."""
    doc = SyntheticDoc("application_form")
    service = random.choice(SERVICES)
    app_no = (f"APP/{random.randint(2023, 2026)}/"
              f"{random.randint(10**5, 10**6 - 1)}")
    name = person()
    dob = date(random.randint(1950, 2005), random.randint(1, 12),
               random.randint(1, 28))
    gender = random.choice(["Male", "Female"])
    address = short_address()
    tel = phone()
    email = f"{name.split()[0].lower()}{random.randint(10, 999)}@gmail.com"
    applied = rand_date()
    doc.add("APPLICATION FORM", size=38, bold=True, space=12)
    doc.add("Department of Revenue Services (Sample Form)", size=24,
            space=30)
    doc.add("Application No: ", (app_no, "ID"))
    doc.add(f"Service Applied For: {service}", space=26)
    doc.add("Applicant Name: ", (name, "PERSON"))
    doc.add("Date of Birth: ", (fmt_date(dob), "DATE"))
    doc.add(f"Gender: {gender}")
    doc.add("Residential Address: ", (address, "ADDRESS"))
    doc.add(f"Mobile: {tel}")
    doc.add(f"Email: {email}", space=26)
    doc.add("Date of Application: ", (fmt_date(applied), "DATE"), space=30)
    doc.add("Declaration: I declare that the above details are true.")
    doc.add("Signature of Applicant", size=22)
    doc.fields = {"application_number": app_no, "scheme": service,
                  "applicant_name": name, "date_of_birth": dob.isoformat(),
                  "gender": gender, "address": address, "phone": tel,
                  "email": email, "application_date": applied.isoformat()}
    return doc


def make_report() -> SyntheticDoc:
    """A short business report with key figures."""
    doc = SyntheticDoc("report")
    topic = random.choice(["Quarterly Sales Performance Report",
                           "Annual Operations Review Report",
                           "Customer Satisfaction Survey Report",
                           "Supply Chain Efficiency Report",
                           "Marketing Campaign Analysis Report"])
    org, author = company(), person()
    when = rand_date()
    growth = round(random.uniform(2, 25), 1)
    revenue = round(random.uniform(1e5, 5e7), 2)
    doc.add(topic, size=36, bold=True, space=20)
    doc.add("Organization: ", (org, "ORG"))
    doc.add("Report Date: ", (fmt_date(when), "DATE"))
    doc.add("Prepared by: ", (author, "PERSON"), space=30)
    doc.add("Executive Summary", size=28, bold=True)
    doc.add(f"Revenue grew {growth}% to Rs. {money(revenue)} this period.")
    doc.add("Operating costs remained stable across all regions.", space=26)
    doc.add("Key Findings", size=28, bold=True)
    doc.add(f"- Customer retention improved to {random.randint(70, 95)}%.",
            x=120)
    doc.add(f"- {random.randint(3, 12)} new distribution partners were "
            "added.", x=120, space=26)
    doc.add("Recommendations", size=28, bold=True)
    doc.add("- Expand digital channels and automate invoicing.", x=120,
            space=26)
    doc.add("Conclusion", size=28, bold=True)
    doc.add("The organization is on track to meet its annual targets.")
    doc.fields = {"title": topic, "organization": org,
                  "report_date": when.isoformat(), "author": author}
    return doc


UTILITIES = [("ELECTRICITY BILL", "Power Distribution Ltd", "kWh"),
             ("WATER BILL", "Water Supply Board", "KL"),
             ("PIPED GAS BILL", "City Gas Ltd", "SCM"),
             ("BROADBAND BILL", "Fibernet Pvt Ltd", "GB")]


def make_utility_bill() -> SyntheticDoc:
    """A utility bill (electricity / water / gas / broadband).

    Used as proof of address in KYC checks. Provider names are made up
    from a Faker city plus a generic suffix.
    """
    if random.random() < 0.3:
        return make_lpg_cash_memo()
    doc = SyntheticDoc("utility_bill")
    title, suffix, unit = random.choice(UTILITIES)
    provider = f"{fake.city()} {suffix}"
    account = str(random.randint(10**9, 10**10 - 1))
    bill_no = f"BL{random.randint(10**6, 10**7 - 1)}"
    bill_date = rand_date()
    period_end = bill_date - timedelta(days=random.randint(1, 5))
    period_start = period_end - timedelta(days=random.choice([29, 30, 59]))
    period = (f"{period_start.strftime('%d/%m/%Y')} to "
              f"{period_end.strftime('%d/%m/%Y')}")
    due = bill_date + timedelta(days=random.choice([10, 15, 21]))
    name = person()
    address = short_address()
    units = random.randint(40, 900)
    charges = round(units * random.uniform(2.5, 9.0), 2)
    arrears = round(random.choice([0, 0, random.uniform(50, 800)]), 2)
    due_amount = round(charges + arrears, 2)
    doc.add((provider, "ORG"), size=34, bold=True, space=10)
    doc.add(title, size=30, bold=True, space=24)
    doc.row([(90, ["Consumer No: ", (account, "ID")]),
             (720, ["Bill No: ", (bill_no, "ID")])])
    doc.row([(90, ["Bill Date: ", (fmt_date(bill_date), "DATE")]),
             (720, ["Due Date: ", (fmt_date(due), "DATE")])], space=26)
    doc.add("Customer Name: ", (name, "PERSON"))
    doc.add("Service Address: ", (address, "ADDRESS"), space=26)
    doc.add(f"Billing Period: {period}")
    tariff = random.choice(["LT-1A Domestic", "Domestic", "Residential"])
    doc.add(f"Tariff: {tariff}")
    doc.add(f"Units Consumed: {units} {unit}", space=26)
    doc.add("Current Charges: ", ("Rs. " + money(charges), "AMOUNT"))
    doc.add("Arrears: ", ("Rs. " + money(arrears), "AMOUNT"))
    doc.add("Total Amount Due: ", ("Rs. " + money(due_amount), "AMOUNT"),
            bold=True, space=26)
    doc.add("Please pay before the due date to avoid disconnection.")
    doc.fields = {"provider": provider, "account_number": account,
                  "bill_number": bill_no, "bill_date": bill_date.isoformat(),
                  "due_date": due.isoformat(), "customer_name": name,
                  "service_address": address, "billing_period": period,
                  "units_consumed": f"{units} {unit}",
                  "amount_due": due_amount}
    return doc


def make_lpg_cash_memo() -> SyntheticDoc:
    """An LPG cylinder refill cash memo, a common Indian address proof.

    Unlike metered bills it has GST lines (like an invoice) but no due
    date or billing period. The agency name is made up from a Faker name.
    """
    doc = SyntheticDoc("utility_bill")
    provider = f"{fake.last_name().upper()} GAS AGENCY"
    consumer = str(random.randint(10**6, 10**7 - 1))
    memo = str(random.randint(10**4, 10**6 - 1))
    bill_date = rand_date()
    name = person().upper()
    address = short_address()
    base = round(random.uniform(780, 960), 2)
    gst = round(base * 0.025, 2)
    total = round(base + 2 * gst, 2)
    doc.add(f"Distributor Code: CC{random.randint(10**5, 10**6 - 1)}  "
            "For 24 hours refill booking dial 1800 000 0000", size=20)
    doc.add((provider, "ORG"), size=32, bold=True, space=10)
    doc.add("LPG CASH MEMO / TAX INVOICE", size=26, bold=True, space=20)
    doc.row([(90, ["Cash Memo No: ", (memo, "ID")]),
             (720, ["Date: ", (fmt_date(bill_date), "DATE")])])
    doc.add(f"GSTIN: {gstin()}", space=20)
    doc.add("Consumer No: ", (consumer, "ID"))
    doc.add("Details of Receiver:")
    doc.add((name, "PERSON"))
    doc.add("Address: ", (address, "ADDRESS"), space=20)
    doc.add("Item: LPG 14.2 KG DOM Cylinder")
    doc.add("Quantity: 1 Cylinder", space=16)
    doc.add(f"Base Rate: Rs. {money(base)}")
    doc.add(f"CGST (2.50%): Rs. {money(gst)}")
    doc.add(f"SGST (2.50%): Rs. {money(gst)}")
    doc.add("Net Amount: ", ("Rs. " + money(total), "AMOUNT"), bold=True,
            space=20)
    doc.add("Use a safety hose. In case of LPG emergency call 1906.")
    doc.fields = {"provider": provider, "account_number": consumer,
                  "bill_number": memo, "bill_date": bill_date.isoformat(),
                  "customer_name": name, "service_address": address,
                  "units_consumed": "1 Cylinder", "amount_due": total}
    return doc


BUILDERS = {"invoice": make_invoice, "id_card": make_id_card,
            "resume": make_resume, "insurance_claim": make_insurance_claim,
            "medical_record": make_medical_record,
            "shipping_document": make_shipping_document,
            "application_form": make_application_form,
            "report": make_report, "utility_bill": make_utility_bill}


# ------------------------------------------------- scan simulation -------
def simulate_scan(image: Image.Image, strength: float = 1.0) -> Image.Image:
    """Make a clean render look like a phone photo / office scan."""
    angle = random.uniform(-2.5, 2.5) * strength
    image = image.rotate(angle, resample=Image.BICUBIC, expand=True,
                         fillcolor=(255, 255, 255))
    image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 0.9)
                                                  * strength))
    array = np.asarray(image).astype(np.float32)
    array *= random.uniform(0.85, 1.0)  # darker paper
    array += np.random.normal(0, 8 * strength, array.shape)
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=random.randint(55, 80))
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


# ------------------------------------------------------------ main -------
def write_rendered(doc: SyntheticDoc, folder: Path, stem: str,
                   fmt: str) -> dict:
    """Save one document as png / scan-jpg / pdf and return its label."""
    image, boxes = doc.render()
    if fmt == "pdf":
        path = folder / f"{stem}.pdf"
        path.write_bytes(doc.render_pdf())
    elif fmt == "jpg":
        path = folder / f"{stem}.jpg"
        simulate_scan(image).save(path, "JPEG", quality=85)
    else:
        path = folder / f"{stem}.png"
        image.save(path)
    text, entities = doc.text_and_entities()
    return {"file": path.name, "format": fmt, "doc_type": doc.doc_type,
            "fields": doc.fields, "text": text, "entities": entities,
            "lines": boxes if fmt == "png" else None}


def main() -> None:
    """Write train.jsonl, the rendered eval set and the samples."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train", type=int, default=1350,
                        help="text-only training documents")
    parser.add_argument("--eval", type=int, default=54,
                        help="rendered evaluation documents")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    Faker.seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUT_DIR / "train.jsonl", "w", encoding="utf-8") as handle:
        for i in range(args.train):
            doc = BUILDERS[DOC_TYPES[i % len(DOC_TYPES)]]()
            text, entities = doc.text_and_entities()
            handle.write(json.dumps({"id": f"train_{i:05d}",
                                     "doc_type": doc.doc_type, "text": text,
                                     "entities": entities,
                                     "fields": doc.fields}) + "\n")
    print(f"wrote {args.train} training documents")

    eval_dir = OUT_DIR / "eval"
    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    eval_dir.mkdir(parents=True)
    formats = ["png", "jpg", "pdf"]
    with open(eval_dir / "labels.jsonl", "w", encoding="utf-8") as handle:
        for i in range(args.eval):
            doc_type = DOC_TYPES[i % len(DOC_TYPES)]
            fmt = formats[(i // len(DOC_TYPES)) % len(formats)]
            label = write_rendered(BUILDERS[doc_type](), eval_dir,
                                   f"{i:03d}_{doc_type}", fmt)
            handle.write(json.dumps(label) + "\n")
    print(f"wrote {args.eval} evaluation documents to {eval_dir}")

    # one demo document per type for the README / UI "try a sample"
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True)
    sample_formats = {"invoice": "jpg", "id_card": "png", "resume": "pdf",
                      "insurance_claim": "jpg", "medical_record": "png",
                      "shipping_document": "pdf", "application_form": "jpg",
                      "report": "png", "utility_bill": "jpg"}
    with open(SAMPLES_DIR / "labels.jsonl", "w", encoding="utf-8") as handle:
        for doc_type, fmt in sample_formats.items():
            label = write_rendered(BUILDERS[doc_type](), SAMPLES_DIR,
                                   f"sample_{doc_type}", fmt)
            handle.write(json.dumps(label) + "\n")
    print(f"wrote {len(sample_formats)} samples to {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
