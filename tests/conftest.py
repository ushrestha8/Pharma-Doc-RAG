import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SAMPLE_PDF = ROOT / "data" / "sample" / "sample_pharma_packet.pdf"