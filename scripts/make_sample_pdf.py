"""Build data/sample/sample_pharma_packet.pdf.

Every company, product, lot number and person in it is FICTIONAL. It exists so
anyone can try the app without real (and possibly confidential) supplier
documents. Run:  python scripts/make_sample_pdf.py
"""

from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample_pharma_packet.pdf"
SCANNED = OUT.with_name("sample_pharma_packet_scanned.pdf")
BANNER = "FICTIONAL SAMPLE DOCUMENT - FOR DEMONSTRATION ONLY"

PAGES = [
    # 1. Cover letter
    """Northwind BioComponents, Inc.
1200 Example Parkway, Springfield

To Whom It May Concern,

Re: Documentation package for the SterilFlow 250 mL single-use bioprocess bag
(part number NW-SF250).

Please find enclosed the Certificate of Quality, packaging specification,
BSE/TSE declaration, material description, supplier qualification summary and
chain of custody for lot NW2405-117.

Storage conditions: store the bags at 15 to 30 degrees C in their original
packaging, away from direct sunlight. Do not freeze. Shelf life is 36 months
from the date of manufacture.

Sincerely,
Dana Rivera, Quality Assurance Manager""",
    # 2-3. Certificate of Quality (two pages)
    """CERTIFICATE OF QUALITY

Product: SterilFlow 250 mL single-use bioprocess bag
Part number: NW-SF250
Lot number: NW2405-117
Date of manufacture: 2024-05-14
Expiration date: 2027-05-13
Quantity released: 1,200 units

Sterilization: gamma irradiation, minimum dose 25 kGy, maximum dose 45 kGy.
Dose verified per ISO 11137-2. Delivered dose for this lot: 31.4 kGy.""",
    """CERTIFICATE OF QUALITY (continued) - Lot NW2405-117

Test results:
- Bacterial endotoxin (LAL): < 0.25 EU/mL - PASS
- Particulates (USP <788>): conforms - PASS
- Leak test (pressure decay, 0.5 psi): no leaks detected - PASS
- Biological indicator sterility test: no growth after 14 days - PASS
- Autoclave compatibility: not applicable (gamma irradiated product)

Released by: Quality Control, 2024-05-20.""",
    # 4. Packaging specification
    """PACKAGING SPECIFICATION  PS-NW-SF250 Rev C

Primary packaging: each bag double-bagged in 4 mil low-density polyethylene
(LDPE) outer bags, heat sealed.
Secondary packaging: 10 bags per corrugated shipping carton, part number
PK-CTN-10.
Carton label: product name, part number, lot number, expiration date,
quantity and storage conditions.

Configuration change history:
- Rev A (2021): initial release.
- Rev B (2022): carton changed from 20 to 10 bags.
- Rev C (2023): added second LDPE outer bag.""",
    # 5. BSE/TSE declaration
    """BSE/TSE DECLARATION

Northwind BioComponents declares that the SterilFlow 250 mL bag (NW-SF250) is
manufactured without any materials of animal origin. No tallow derivatives,
gelatin or other ruminant-derived substances are used in the film, tubing,
connectors or processing aids.

The product therefore presents no risk of transmissible spongiform
encephalopathy (TSE) and complies with EMA/410/01 rev.3.""",
    # 6. Material description
    """MATERIAL DESCRIPTION

Materials of construction:
- Fluid contact film layer: ultra-low-density polyethylene (ULDPE)
- Gas barrier layer: ethylene vinyl alcohol (EVOH)
- Outer layer: polyamide (nylon)
- Tubing: platinum-cured silicone
- Connectors: polycarbonate

Sterilization compatibility: gamma irradiation up to 50 kGy. Not suitable for
autoclave sterilization. Operating temperature range: 2 to 40 degrees C.""",
    # 7. Supplier qualification
    """SUPPLIER QUALIFICATION SUMMARY

Supplier: Northwind BioComponents, Inc.
Certifications: ISO 9001:2015 (certificate 44-QM-2291) and ISO 13485:2016
(certificate 44-MD-1187), both valid until 2026-09-30.
Last on-site audit: 2024-02-07, no critical or major findings, two minor
observations, both closed.
Approved products: SterilFlow 250 mL (NW-SF250), SterilFlow 1 L (NW-SF1000).""",
    # 8. Chain of custody
    """CHAIN OF CUSTODY

Lot NW2405-117
1. Film extrusion: Northwind plant 2, Springfield, 2024-05-02.
2. Bag assembly in ISO Class 7 cleanroom: 2024-05-14.
3. Gamma irradiation at Bright Sterilization Services: 2024-05-16.
4. Final QC release: 2024-05-20.
5. Shipped to customer warehouse by temperature-monitored truck: 2024-05-22.

Manufactured assemblies traceable by lot number on every carton label.""",
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for body in PAGES:
        page = doc.new_page()  # US Letter
        page.insert_text((50, 40), BANNER, fontsize=8, color=(0.7, 0, 0))
        page.insert_textbox(pymupdf.Rect(50, 60, 560, 760), body, fontsize=11)
    doc.save(OUT)
    print(f"Wrote {OUT} ({len(PAGES)} pages)")

    # A "scanned" copy: every page turned into a picture, so there is no text layer
    # and the app has to use OCR, like a real scanned certificate.
    scanned = pymupdf.open()
    for page in doc:
        pix = page.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
        new_page = scanned.new_page(width=page.rect.width, height=page.rect.height)
        new_page.insert_image(new_page.rect, pixmap=pix)
    scanned.save(SCANNED, deflate=True)
    print(f"Wrote {SCANNED} (image-only, needs OCR)")


if __name__ == "__main__":
    main()
