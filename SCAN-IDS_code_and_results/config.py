"""SCAN-IDS configuration. Values follow Tables 2, 4, 5 and 6 of the manuscript."""
SEED = 42

ATTACK_CLASSES = ["Normal", "DoS Attack", "Fuzzy Attack", "Replay Attack", "RPM Spoofing",
                  "Gear Spoofing", "Brake Spoofing", "Steering Spoofing", "Speed Spoofing",
                  "Sensor Flooding"]

SEVERITY_MAP = {"Normal": "Low", "DoS Attack": "Critical", "Fuzzy Attack": "Medium",
                "Replay Attack": "Medium", "RPM Spoofing": "High", "Gear Spoofing": "Critical",
                "Brake Spoofing": "Critical", "Steering Spoofing": "Critical",
                "Speed Spoofing": "High", "Sensor Flooding": "High"}

FRAME_COUNTS = {"Normal": 250000, "DoS Attack": 30000, "Fuzzy Attack": 30000,
                "Replay Attack": 30000, "RPM Spoofing": 30000, "Gear Spoofing": 30000,
                "Brake Spoofing": 25000, "Steering Spoofing": 25000,
                "Speed Spoofing": 25000, "Sensor Flooding": 25000}

# Table 4: upper bound of each identifier block
ECU_BLOCKS = [(0x0FF, "Engine"), (0x1FF, "Transmission"), (0x2FF, "ABS"), (0x3FF, "Steering"),
              (0x4FF, "ADAS"), (0x57F, "Body"), (0x5FF, "Battery"), (0x67F, "Bus"),
              (0x6FF, "Wheel"), (0x77F, "Airbag"), (0x7FF, "Unknown")]

# Synthetic normal traffic: CAN ID -> relative period (scaled so the normal rate is 250 frames/s)
NORMAL_PERIODS = {0x0C0: 1, 0x0D0: 2, 0x1A0: 2, 0x1B0: 5, 0x2B0: 1, 0x2C0: 2, 0x3D0: 1,
                  0x3E0: 5, 0x420: 2, 0x4A0: 2, 0x510: 10, 0x590: 10, 0x610: 10,
                  0x6C4: 1, 0x6D0: 2, 0x710: 10}
NORMAL_DURATION_S = 1000.0          # 250,000 normal frames

SPOOF_TARGET = {"RPM Spoofing": 0x0C0, "Gear Spoofing": 0x1A0, "Brake Spoofing": 0x2B0,
                "Steering Spoofing": 0x3D0, "Speed Spoofing": 0x6C4}

# Table 2 injection intervals in seconds (min, max)
INTERVAL = {"DoS Attack": (0.0003, 0.0003), "Fuzzy Attack": (0.005, 0.015),
            "RPM Spoofing": (0.0095, 0.0105), "Gear Spoofing": (0.019, 0.021),
            "Brake Spoofing": (0.0095, 0.0105), "Steering Spoofing": (0.0095, 0.0105),
            "Speed Spoofing": (0.0095, 0.0105), "Sensor Flooding": (0.0009, 0.0011)}
REPLAY_DELAY_S = (0.05, 0.5)
EPISODES = 10                       # separate attack episodes per category
SPEED_OFFSET_KMH = 40
STEERING_OFFSET_RAW = 300           # +/-30 degrees at 0.1 degree per bit
RPM_SCALE = 4                       # raw = rpm * 4, bytes 0-1, big-endian
