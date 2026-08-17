"""
Sample PDF Generator: Generates a realistic multi-page enterprise SEC filing / Technical Architecture document
with structured tables and visual diagram blocks for testing multi-modal ingestion.
"""

import fitz
from pathlib import Path

def generate_sample_pdf(output_path: str = "data/samples/enterprise_sec_filing.pdf"):
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()

    # --- Page 1: Corporate Governance & Subsidiaries ---
    page1 = doc.new_page(width=595, height=842) # A4
    page1.insert_text(
        (50, 60),
        "UNITED STATES SECURITIES AND EXCHANGE COMMISSION\nANNUAL REPORT PURSUANT TO SECTION 13 OF THE EXCHANGE ACT",
        fontsize=11,
        fontname="helv",
        color=(0.1, 0.1, 0.1)
    )
    page1.insert_text(
        (50, 110),
        "ALPHABET INC. - 2024 COMPREHENSIVE STRATEGY & GOVERNANCE",
        fontsize=14,
        fontname="helv",
        color=(0.1, 0.2, 0.6)
    )
    p1_text = """
1. Business Overview and Subsidiary Hierarchy
Alphabet Inc. is a multinational technology conglomerate established as the parent holding company for Google LLC and its various subsidiaries. 

Corporate Structure and Executive Leadership:
- Alphabet Inc. owns 100% of Google LLC, DeepMind Technologies, and Waymo LLC.
- Sundar Pichai serves as Chief Executive Officer of Alphabet Inc. and Google LLC.
- Demis Hassabis serves as CEO of Google DeepMind, leading frontier artificial intelligence research.
- Ruth Porat serves as President and Chief Investment Officer of Alphabet.

Core Business Operations:
- Google LLC encompasses Google Search, YouTube, Android, Google Play, and Google Cloud.
- DeepMind Technologies develops the Gemini series of multi-modal foundation models and AlphaFold.
- Waymo LLC develops autonomous vehicle driving systems and operates commercial robotaxi fleets in Phoenix, San Francisco, and Los Angeles.
"""
    page1.insert_text((50, 150), p1_text.strip(), fontsize=10, fontname="helv", color=(0.15, 0.15, 0.15))

    # --- Page 2: Financial Performance & Segment Tables ---
    page2 = doc.new_page(width=595, height=842)
    page2.insert_text((50, 60), "FINANCIAL RESULTS BY OPERATING SEGMENT (in Millions of USD)", fontsize=13, fontname="helv", color=(0.1, 0.2, 0.6))

    table_text = """
The following table summarizes our revenue and operating income performance by business segment for FY 2024:

| Segment Name | Q1 2024 Revenue | Q2 2024 Revenue | Operating Margin | YoY Growth (%) |
| Google Search & Other | $46,156 | $48,509 | 38.5% | +14.0% |
| YouTube Advertising | $8,090 | $8,663 | 31.0% | +13.0% |
| Google Cloud Platform (GCP) | $9,574 | $10,347 | 11.2% | +28.8% |
| Google Subscriptions & Devices | $8,739 | $9,312 | 22.4% | +14.4% |
| Other Bets (Waymo, Verily) | $495 | $365 | -120.0% | -26.0% |
| Total Consolidated Revenues | $80,539 | $84,742 | 32.4% | +13.6% |

Key Financial Observations:
- Google Cloud Platform exceeded $10 Billion in quarterly revenue for the first time in Q2 2024, achieving an operating income of $1.17 Billion.
- Capital expenditures increased to $13.2 Billion in Q2 2024, driven primarily by investments in technical infrastructure including servers and data centers for AI workloads.
"""
    page2.insert_text((50, 90), table_text.strip(), fontsize=10, fontname="helv", color=(0.15, 0.15, 0.15))

    # --- Page 3: AI Infrastructure & Technical Architecture Schematics ---
    page3 = doc.new_page(width=595, height=842)
    page3.insert_text((50, 60), "TECHNICAL ARCHITECTURE: AI INFRASTRUCTURE & VERTEX AI", fontsize=13, fontname="helv", color=(0.1, 0.2, 0.6))

    p3_text = """
Figure 1: Enterprise Multi-Modal Generative AI Architecture:
The core enterprise AI infrastructure connects hardware accelerators, distributed storage, and model serving layers:

Architecture Components:
1. Hardware Layer: Built upon custom Google Cloud TPU v5p accelerators and NVIDIA H100 Tensor Core GPU clusters connected via 3.2 Tbps Jupiter optical interconnect fabrics.
2. Data & Feature Store: BigQuery and Spanner handle petabyte-scale structured analytics and knowledge graphs.
3. Model Layer: DeepMind Gemini 1.5 Pro and Flash foundation models are deployed with 2M token context windows.
4. Orchestration & Serving: Vertex AI provides enterprise model fine-tuning, RAG grounding, and vector indexing.
5. Security & Governance: VPC Service Controls and Customer-Managed Encryption Keys (CMEK) ensure enterprise compliance.
"""
    page3.insert_text((50, 90), p3_text.strip(), fontsize=10, fontname="helv", color=(0.15, 0.15, 0.15))

    # Draw visual schematic box
    rect = fitz.Rect(50, 360, 545, 500)
    page3.draw_rect(rect, color=(0.2, 0.4, 0.8), fill=(0.95, 0.97, 1.0), width=1.5)
    page3.insert_text((70, 390), "[Schematic Diagram: Vertex AI Multi-Modal Graph Pipeline]", fontsize=11, fontname="helv", color=(0.1, 0.3, 0.7))
    page3.insert_text((70, 420), "TPU v5p / H100 Clusters ===> DeepMind Gemini 1.5 Pro ===> Vertex AI Model API", fontsize=10, fontname="courier", color=(0.2, 0.2, 0.2))
    page3.insert_text((70, 450), "BigQuery Knowledge Graph ===> Vector Embeddings ===> RRF Hybrid Retriever", fontsize=10, fontname="courier", color=(0.2, 0.2, 0.2))
    page3.insert_text((70, 480), "Enterprise Client Application <=== LangGraph Multi-Hop Reasoning Engine", fontsize=10, fontname="courier", color=(0.2, 0.2, 0.2))

    doc.save(str(p))
    doc.close()
    print(f"Sample PDF successfully generated at {p.resolve()}")

if __name__ == "__main__":
    generate_sample_pdf()
