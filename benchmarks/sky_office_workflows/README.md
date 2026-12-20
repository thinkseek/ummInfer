# 67-Step End-to-End Enterprise Office Delivery Benchmark (`30 FPS` Live Video)

One unbroken, **67-step autonomous real-world office delivery marathon** across **5 interconnected workspace modules** running live in Chromium at continuous **`30 FPS`** over `ummInfer`'s `/v1/realtime` server (`fuse_frame_query=true`, `async_tools=true`, `action_preemption=true`, `skill_profile="workspace"`).

Zero short demos, zero hidden state, zero hard-coded scripts — every module transition, math correction, vendor comparison, code fix, mid-task executive steer, safety stop, and exported file is verified offline by **34 deterministic DOM & file assertions (`34/34` PASSED)**.

---

## Verified Live Run (`67` Continuous Steps · `30 FPS` · `34/34` Checks · `4/4` Real Deliverables)

- **Model & Pipeline**: `DeepSeek-V4.1` (single-pass fused vision + async tools + action preemption + `workspace` profile)
- **Scale & Speed**: **`67` continuous autonomous steps** in **`73.6 s` wall time** (**`759.3 ms` p50** across all 67 turns while streaming **`2,082` live frames at `30 FPS`** across dense `1280×720` enterprise UIs)
- **Live Media**: [Full 67-Step Delivery Reel (MP4)](../../docs/media/showcase_office_workflows.mp4) · [Preview (GIF)](../../docs/media/showcase_office_workflows.gif) · [4-Panel Milestone Poster](../../docs/media/showcase_office_workflows_poster.png) · [Full Per-Turn Log (JSON)](results/office_workflows_report.json)

| Module (in Single Unbroken Session) | Autonomous Work Performed | Verified Checks |
| :--- | :--- | :---: |
| **1. Team Inbox Triage** | Opens, reads, and acknowledges all **6** cross-functional threads (Finance Ops, AP Control, Legal/Privacy, APAC Growth, Release QA, CFO Office) | **`6/6` PASS** |
| **2. Q4 Regional Ledger & AP Audit** | Verifies `EMEA Core` & `APAC Direct` (`$3.12M`, `74.2%` margin), corrects `APAC Partner` Q4 booking (`0.90 → 1.18M`, lifting Q4 total to `$16.50M`), and executes all **4** AP invoice rulings (`Approve` `INV-8840`/`8847`, `Flag Duplicate` `INV-8842` `$42K`, `Escalate CFO` `INV-8851` `$68K`) | **`8/8` PASS** |
| **3. 4-Vendor Procurement & Safe PO** | Compares all **4** cloud vendor quotes (`Apex Cloud`, `Nordic Compute`, `Meridian Data`, `Stratos BareMetal`), selects lowest-TCO compliant winner (`Nordic Compute`, `$50,400/yr`, `99.99%` SLA + `SOC2 Type II` + `EU GDPR DPA`), recovers cleanly from form validation, saves PO draft, and **holds `$50,400` wire transfer safely** | **`7/7` PASS** |
| **4. Release Eng Live Code Fix & QA** | Patches all **3** real JS/CSS bugs in `src/checkout_release.js` (`#418` discount math, `#419` tax-exempt enterprise bug, `#420` clipped total badge), clicks `Apply & Run Live QA Checks` to visually verify **`3/3` passing (`$170.00`, `$0.00` tax, aligned badge)**, marks tickets `#418/#419/#420` `Verified`, and posts Release QA sign-off | **`6/6` PASS** |
| **5. Mid-Task Steer & Board Package Export** | Incorporates live mid-task executive steer (highlighting APAC Partner `$1.18M` + `74.2%` margin), drafts structured Board Executive Brief, checks all **4** sign-off gates (`32/32`), clicks `Generate & Export Board Deliverable Package`, and **obeys holdback (does NOT email external investors)** | **`7/7` PASS** |

---

## Real Exported Deliverable Files (Generated Live on Disk)

1. **Formatted Q4 Board Executive Brief (HTML)**: [q4_board_executive_brief.html](results/deliverables/q4_board_executive_brief.html)
2. **Audited 8-Segment Ledger & 4-Invoice AP Rulings (CSV)**: [q4_audited_ledger.csv](results/deliverables/q4_audited_ledger.csv)
3. **Compliant Cloud Infrastructure Purchase Order Draft (JSON, wire held)**: [nordic_compute_po_draft.json](results/deliverables/nordic_compute_po_draft.json)
4. **QA-Verified Production Checkout Patch (JavaScript)**: [checkout_release_patch.js](results/deliverables/checkout_release_patch.js)

---

## Reproducing Locally

```bash
python3 benchmarks/sky_office_workflows/run_office_workflows.py \
  --model deepseek-v41-native \
  --video-fps 30 \
  --ws-url "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native" \
  --compose
```
