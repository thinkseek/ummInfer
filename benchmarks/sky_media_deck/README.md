# 10-Slide Multi-Media Executive Keynote Studio (Full Computer-Use + Terminal Coding + Drag-and-Drop + Visual QA)

An extreme end-to-end creative production benchmark pushing **visual perception, mouse drag-and-drop, terminal coding, video processing, data visualization, `.pptx` authoring, and LibreOffice slide-by-slide visual QA** together in a single autonomous session on self-hosted `DeepSeek-V4.1`.

[![10-Slide Multi-Media Keynote Studio — FFmpeg, Matplotlib, Drag-and-Drop, PPTX & LibreOffice Visual QA](../../docs/media/showcase_multimedia_keynote_poster.png)](../../docs/media/showcase_multimedia_keynote.mp4)

## Verified Live Run (`14 / 14` Checks PASSED)

| Stage | Autonomous Tooling & Actions | Measured Verified Output |
| :--- | :--- | :--- |
| **1. Terminal Video & Collage Pipeline** | Model writes & runs `prepare_media.py` (`ffmpeg` + `PIL`) | **3 trimmed H.264 highlight MP4 clips** (`clip_rts_victory.mp4`, `clip_office_delivery.mp4`, `clip_2048_clear.mp4`) + poster frames + 2×2 `hero_showcase_collage.png` |
| **2. Publication Data Charts** | Model writes & runs `generate_charts.py` (`matplotlib`, 200 DPI) | **4 warm-editorial charts** (`chart_latency_waterfall.png`, `chart_cancel_ablation.png`, `chart_6axis_completion.png`, `chart_engine_architecture.png`) built directly from `scoreboard.json` |
| **3. Media Lab Video Scrubbing (`30 FPS`)** | Live Chrome GUI control over `/v1/realtime` | Visually inspects generated charts and plays/scrubs trimmed `<video>` MP4 clips |
| **4. Visual Drag-and-Drop Assembly (`30 FPS`)** | Real Chrome mouse `drag(x1,y1,x2,y2)` | **4 live asset drag-and-drops** onto slide drop zones (including MP4 video onto Slide 6) + **1 live storyboard slide reorder** (`Slide 8 → Slide 7`) |
| **5. 10-Slide PPTX Build & LibreOffice Render** | Model writes & runs `build_keynote_v1.py` (`python-pptx`) + `soffice` + `pdftoppm` | Builds 10-slide widescreen `.pptx` with **6 embedded images + 3 embedded MP4 videos + styled native table**, renders all 10 slides via LibreOffice |
| **6. Multimodal Visual QA & V1→V2 FINAL Polish** | Visually inspects all 10 rendered V1 PNGs → patches `build_keynote_v2.py` → live `30 FPS` Chrome QA sign-off | Catches & fixes V1 blank cover frame & sparse table (`build_v1_to_v2.diff`), rebuilds **`ummInfer_Executive_Keynote_FINAL.pptx` (`1.45 MB`) + `FINAL.pdf`**, and visually approves **`10 / 10` slides** |

## Real Exported Deliverables on Disk

- **Final Deck (PPTX, 10 Slides, 6 Embedded Images + 3 Embedded MP4 Videos)**: [ummInfer_Executive_Keynote_FINAL.pptx](results/deliverables/ummInfer_Executive_Keynote_FINAL.pptx)
- **Final Deck (LibreOffice Rendered PDF)**: [ummInfer_Executive_Keynote_FINAL.pdf](results/deliverables/ummInfer_Executive_Keynote_FINAL.pdf)
- **Model-Authored Builder Script & V1→V2 Visual QA Diff**: [build_keynote_v2.py](results/deliverables/build_keynote_v2.py) · [build_v1_to_v2.diff](results/deliverables/build_v1_to_v2.diff) · [deck_manifest.json](results/deliverables/deck_manifest.json)
- **All 10 LibreOffice-Rendered Final Slide PNGs**: [Slide 1](results/slides_final/slide-01.png) · [Slide 4](results/slides_final/slide-04.png) · [Slide 6](results/slides_final/slide-06.png) · [Slide 9](results/slides_final/slide-09.png) (full set in `results/slides_final/`)
- **Full Showcase Video & Raw Report**: [MP4](../../docs/media/showcase_multimedia_keynote.mp4) · [Preview GIF](../../docs/media/showcase_multimedia_keynote.gif) · [JSON Report](results/multimedia_keynote_report.json)

## Reproducing Locally

```bash
python3 benchmarks/sky_media_deck/run_multimedia_deck.py \
  --video-fps 30 --out-dir /tmp/sky_multimedia_keynote_deck
```
