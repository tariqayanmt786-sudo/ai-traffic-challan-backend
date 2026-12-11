import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
from ultralytics import YOLO

app = FastAPI(title="AI Traffic Challan Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# YOLOv8 model load karein
model = YOLO("yolov8n.pt")

DB_FILE = "vehicles_db.json"

DEFAULT_VEHICLES = {
    "RNK3400": {"name": "Tariq Mahmood", "phone": "03007894512"},
    "RNM3447": {"name": "Ayan Khan", "phone": "03017654321"},
    "LEA1234": {"name": "Muhammad Bilal", "phone": "03009876543"},
    "RYK2026": {"name": "Usman Ghani", "phone": "03214567890"},
    "RNP101": {"name": "Kamran Ali", "phone": "03025551122"},
    "ABC123": {"name": "Sajid Hussain", "phone": "03331239876"},
    "ICT786": {"name": "Zeeshan Ahmed", "phone": "03129998877"},
    "KHI4521": {"name": "Farhan Siddiqui", "phone": "03451122334"},
}

SAMPLE_OWNER_NAMES = [
    "Hamza Tariq",
    "Bilal Ahmed",
    "Usman Raza",
    "Zeeshan Malik",
    "Kamran Shah",
    "Fahad Iqbal",
    "Salman Yousaf",
    "Adnan Butt",
    "Noman Sheikh",
    "Imran Siddiqui",
    "Waqas Mehmood",
    "Taimoor Abbasi",
    "Asadullah Khan",
    "Rizwan Javed",
    "Hassan Nawaz",
]

SAMPLE_PHONE_PREFIXES = ["0300", "0301", "0302", "0312", "0321", "0333", "0345"]


def normalize_plate(plate: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", plate.upper())


def load_vehicles() -> dict:
    if not os.path.exists(DB_FILE):
        with open(DB_FILE, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_VEHICLES, f, indent=2)
        return DEFAULT_VEHICLES.copy()
    with open(DB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_vehicles(data: dict):
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def generate_owner_for_plate(clean_plate: str) -> dict:
    digest = hashlib.sha256(clean_plate.encode("utf-8")).hexdigest()
    num = int(digest[:8], 16)
    name = SAMPLE_OWNER_NAMES[num % len(SAMPLE_OWNER_NAMES)]
    prefix = SAMPLE_PHONE_PREFIXES[(num // 7) % len(SAMPLE_PHONE_PREFIXES)]
    last_seven = f"{(num % 9000000) + 1000000}"
    return {
        "name": name,
        "phone": f"{prefix}{last_seven}",
    }


class OwnerRegisterRequest(BaseModel):
    plate: str
    name: str
    phone: str = ""


@app.get("/")
def root():
    return {"status": "AI Traffic Challan Server is running"}


@app.post("/detect-violation/")
async def detect_violation(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "")[1] or ".jpg"
    fd, temp_filename = tempfile.mkstemp(prefix=f"temp_{uuid.uuid4().hex}_", suffix=suffix)
    os.close(fd)
    try:
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Confidence threshold 0.25 rakha hai taake half-cropped bike/car bhi detect ho
        results = model(temp_filename, conf=0.25)

        detected_objects = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                detected_objects.append(label)

        print("Detected Objects:", detected_objects)

        # Violation Mapping Logic
        violation = "Without Helmet"
        fine = "500"

        if "motorcycle" in detected_objects or "bicycle" in detected_objects:
            violation = "Without Helmet"
            fine = "500"
        elif "car" in detected_objects or "truck" in detected_objects or "bus" in detected_objects:
            violation = "No Seatbelt"
            fine = "750"
        elif "traffic light" in detected_objects:
            violation = "Red Light Violation"
            fine = "1500"
        elif "person" in detected_objects:
            # Agar bike ka sirf handle/rider nazar aaye
            violation = "Without Helmet"
            fine = "500"
        else:
            violation = "Illegal Parking"
            fine = "800"

        return {
            "status": "success",
            "detected_objects": detected_objects,
            "violation": violation,
            "fine": fine,
        }

    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)


@app.get("/owner-info")
def get_owner_info(plate: str):
    clean_plate = normalize_plate(plate)
    if not clean_plate:
        return {"found": False, "plate": "", "name": "", "phone": ""}

    db = load_vehicles()
    if clean_plate not in db:
        db[clean_plate] = generate_owner_for_plate(clean_plate)
        save_vehicles(db)

    return {
        "found": True,
        "plate": clean_plate,
        "name": db[clean_plate].get("name", ""),
        "phone": db[clean_plate].get("phone", ""),
    }


@app.post("/register-owner")
def register_owner(req: OwnerRegisterRequest):
    clean_plate = normalize_plate(req.plate)
    if not clean_plate or not req.name.strip():
        return {"saved": False, "message": "Plate and name are required"}

    db = load_vehicles()
    db[clean_plate] = {
        "name": req.name.strip(),
        "phone": req.phone.strip(),
    }
    save_vehicles(db)
    return {"saved": True, "plate": clean_plate}